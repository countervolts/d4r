// "Share my DLSS times", a button in d4r's tab: each press measures the running model for ten seconds, then its stages for
// three (only where the model runs on Vulkan for now: the D3D12 engine gives the total), and sends the result
// to d4r.ayois.gay (web/performance). Nothing is timed or sent without a press. The first one makes a random ID, which
// leads to the player's own report and lets them delete it; it is kept outside the game, so all games share one report.
#define D4R_D3D12_SPLIT_DECL 1
#include "d4r_nvngx_shim_internal.h"
#include "d4r_share.h"
#include "optiscaler_plugin.h"
#include <bcrypt.h>
#include <shellapi.h>
#include <winhttp.h>

#ifndef D4R_SHARE_VERSION
#define D4R_SHARE_VERSION "dev"
#endif

namespace
{
constexpr const char* kSite = "https://d4r.ayois.gay";

struct Share
{
    std::mutex mutex;
    bool loaded = false;
    std::string id, code; // the private ID and the report's address, once something was shared
    std::string status;
    bool starting = false; // the button was pressed and the site has not given its ticket yet
    std::string ticket;
    d4r_share::Sampler sampler;
    d4r_share::System system;
    bool systemKnown = false;
};
Share g_share;
std::atomic<double> g_fsrRrSeen{-1e9}; // seconds
constexpr const char* kFsrRr = "Not shared: FSR Ray Regeneration is on, and this is only for DLSS.";

double now_seconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool wine()
{
    static const bool found = GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "wine_get_version") != nullptr;
    return found;
}

// ~/.config/d4r of the Linux user (each game has a Windows profile of its own), %LOCALAPPDATA%\d4r on Windows
std::wstring share_folder()
{
    wchar_t text[1024] = {};
    const DWORD length = GetEnvironmentVariableW(wine() ? L"WINEHOMEDIR" : L"LOCALAPPDATA", text, DWORD(std::size(text)));
    if (length == 0 || length >= std::size(text)) return {};
    std::wstring folder = text;
    if (!wine()) return folder + L"\\d4r";
    if (folder.rfind(L"\\??\\", 0) == 0) folder[1] = L'\\'; // the NT form of the path to the Win32 one
    return folder + L"\\.config\\d4r";
}

// D4R_SHARE_URL=http://127.0.0.1:8083 sends to a site on this PC instead (localhost works too). Nothing then goes to the real one.
std::string site()
{
    static const std::string address = [] {
        std::string other = env_string("D4R_SHARE_URL");
        while (!other.empty() && other.back() == '/') other.pop_back();
        return other.empty() ? std::string(kSite) : other;
    }();
    return address;
}

// Another site has an ID of its own, so deleting there never loses the one that can delete the real results.
std::wstring id_file() { return share_folder() + (site() == kSite ? L"\\share-id" : L"\\share-id-local"); }

std::string read_id()
{
    std::string text;
    if (share_folder().empty() || !read_whole_file(id_file(), text)) return {};
    const size_t at = text.find("id=");
    const std::string id = at == std::string::npos ? std::string() : text.substr(at + 3, 36);
    return d4r_share::is_id(id) ? id : std::string();
}

bool write_id(const std::string& id)
{
    const std::wstring folder = share_folder();
    if (folder.empty()) return false;
    CreateDirectoryW(folder.substr(0, folder.rfind(L'\\')).c_str(), nullptr);
    CreateDirectoryW(folder.c_str(), nullptr);
    const std::string text = "# The ID of the DLSS times you shared from the D4R tab. Keep it to yourself: it can delete them.\nid=" + id + "\n";
    HANDLE file = CreateFileW(id_file().c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    DWORD written = 0;
    const bool ok = WriteFile(file, text.data(), DWORD(text.size()), &written, nullptr) && written == text.size();
    CloseHandle(file);
    return ok;
}

std::string code_of(const std::string& id)
{
    const std::string text = "d4r-report:" + id;
    uint8_t digest[32] = {};
    BCRYPT_ALG_HANDLE algorithm = nullptr;
    if (BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0) return {};
    BCRYPT_HASH_HANDLE hash = nullptr;
    const bool ok = BCryptCreateHash(algorithm, &hash, nullptr, 0, nullptr, 0, 0) >= 0 &&
        BCryptHashData(hash, reinterpret_cast<PUCHAR>(const_cast<char*>(text.data())), ULONG(text.size()), 0) >= 0 &&
        BCryptFinishHash(hash, digest, sizeof(digest), 0) >= 0;
    if (hash) BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(algorithm, 0);
    return ok ? d4r_share::code_of(digest) : std::string();
}

// The mutex is held.
void load(Share& share)
{
    if (share.loaded) return;
    share.loaded = true;
    share.id = read_id();
    share.code = share.id.empty() ? std::string() : code_of(share.id);
}

void start(); // what the button does

// Development: D4R_SHARE_TIMES "window,patience" in seconds; D4R_SHARE_PRESS "a,b" presses the button that many
// seconds after the first frame, for test programs without a menu and only towards a site on this PC.
struct Development
{
    double press[2] = {-1, -1};
    double started = -1;
    Development()
    {
        if (site().rfind("http://", 0) != 0) return;
        auto& sampler = g_share.sampler;
        std::sscanf(env_string("D4R_SHARE_TIMES").c_str(), "%lf,%lf", &sampler.window, &sampler.patience);
        std::sscanf(env_string("D4R_SHARE_PRESS").c_str(), "%lf,%lf", &press[0], &press[1]);
    }
    void frame(double now)
    {
        if (started < 0) started = now;
        for (double& at : press)
            if (at >= 0 && now - started >= at)
            {
                at = -1;
                start();
            }
    }
};
// The mutex is held.
Development& development()
{
    static Development options;
    return options;
}

// POSTs a small JSON body and returns the HTTP status (0: no answer) and the start of what the site says. WinHTTP comes from System32 by name, as a
// winhttp.dll next to the game is some mod's loader.
unsigned post(const std::string& address, const std::string& body, std::string* answer = nullptr)
{
    static const HMODULE library = LoadLibraryExW(L"winhttp.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (library == nullptr) return 0;
#define D4R_HTTP(name) const auto name = reinterpret_cast<decltype(&::name)>(reinterpret_cast<void*>(GetProcAddress(library, #name)))
    D4R_HTTP(WinHttpCrackUrl); D4R_HTTP(WinHttpOpen); D4R_HTTP(WinHttpConnect); D4R_HTTP(WinHttpOpenRequest);
    D4R_HTTP(WinHttpSendRequest); D4R_HTTP(WinHttpReceiveResponse); D4R_HTTP(WinHttpQueryHeaders);
    D4R_HTTP(WinHttpSetTimeouts); D4R_HTTP(WinHttpCloseHandle); D4R_HTTP(WinHttpReadData);
#undef D4R_HTTP
    if (!WinHttpCrackUrl || !WinHttpOpen || !WinHttpConnect || !WinHttpOpenRequest || !WinHttpSendRequest ||
        !WinHttpReceiveResponse || !WinHttpQueryHeaders || !WinHttpSetTimeouts || !WinHttpCloseHandle || !WinHttpReadData)
        return 0;
    const std::wstring url = widen(address);
    wchar_t host[256] = {}, path[256] = {};
    URL_COMPONENTS parts = {};
    parts.dwStructSize = sizeof(parts);
    parts.lpszHostName = host; parts.dwHostNameLength = DWORD(std::size(host));
    parts.lpszUrlPath = path; parts.dwUrlPathLength = DWORD(std::size(path));
    if (!WinHttpCrackUrl(url.c_str(), 0, 0, &parts)) return 0;
    const bool secure = parts.nScheme == INTERNET_SCHEME_HTTPS;
    if (!secure && std::wcscmp(host, L"127.0.0.1") != 0 && std::wcscmp(host, L"localhost") != 0) return 0; // the ID travels encrypted
    DWORD status = 0;
    if (const HINTERNET session = WinHttpOpen(L"d4r", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0))
    {
        WinHttpSetTimeouts(session, 8000, 8000, 8000, 8000);
        if (const HINTERNET connection = WinHttpConnect(session, host, parts.nPort, 0))
        {
            if (const HINTERNET request = WinHttpOpenRequest(connection, L"POST", path, nullptr, WINHTTP_NO_REFERER,
                                                             WINHTTP_DEFAULT_ACCEPT_TYPES, secure ? WINHTTP_FLAG_SECURE : 0))
            {
                DWORD size = sizeof(status);
                if (!WinHttpSendRequest(request, L"Content-Type: application/json", DWORD(-1), const_cast<char*>(body.data()),
                                        DWORD(body.size()), DWORD(body.size()), 0) ||
                    !WinHttpReceiveResponse(request, nullptr) ||
                    !WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX,
                                         &status, &size, WINHTTP_NO_HEADER_INDEX))
                {
                    status = 0;
                    logf("share: no answer from the site (error %lu)", GetLastError()); // 12007: name not found, 12175: TLS
                }
                char text[256];
                DWORD count = 0;
                while (status != 0 && answer != nullptr && answer->size() < 1024 && WinHttpReadData(request, text, sizeof(text), &count) && count != 0)
                    answer->append(text, count);
                WinHttpCloseHandle(request);
            }
            WinHttpCloseHandle(connection);
        }
        WinHttpCloseHandle(session);
    }
    return status;
}

// The real card and driver: OptiScaler shows games an NVIDIA name, so the card comes from its PCI IDs.
d4r_share::System find_system()
{
    d4r_share::System system;
    system.build = D4R_SHARE_VERSION;
    system.os = wine() ? "linux" : "windows";
    char text[64] = {};
    if (wine())
    {
        const std::string pci = env_string("D4R_RENDER_PCI");
        const auto number = [&](const wchar_t* name, unsigned& value) {
            HANDLE file = CreateFileW((widen("Z:\\sys\\bus\\pci\\devices\\" + pci) + name).c_str(), GENERIC_READ,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
            if (file == INVALID_HANDLE_VALUE) return false;
            char bytes[32] = {};
            DWORD count = 0;
            const bool ok = ReadFile(file, bytes, sizeof(bytes) - 1, &count, nullptr) && std::sscanf(bytes, "%x", &value) == 1;
            CloseHandle(file);
            return ok;
        };
        unsigned vendor = 0, device = 0, revision = 0;
        if (pci.empty() || !number(L"\\vendor", vendor) || vendor != 0x1002 || !number(L"\\device", device) || !number(L"\\revision", revision))
            return system;
        std::snprintf(text, sizeof(text), "%04x:%02x", device & 0xffff, revision & 0xff);
        system.gpu = text;
        if (g_vk.physical != VK_NULL_HANDLE && d4r::vkTable.GetPhysicalDeviceProperties2 != nullptr)
        {
            VkPhysicalDeviceVulkan12Properties v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
            VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &v12};
            d4r::vkTable.GetPhysicalDeviceProperties2(g_vk.physical, &properties);
            system.driver = d4r_share::driver_word(v12.driverID == VK_DRIVER_ID_MESA_RADV ? "Mesa" : "AMD", v12.driverInfo);
        }
        return system;
    }
    amd_render_generation(nullptr); // a Vulkan or vkd3d-proton game has not looked its card up yet
    if (g_renderPciId == 0 || g_renderDriverVersion == 0) return system;
    std::snprintf(text, sizeof(text), "%04x:%02x", g_renderPciId >> 8 & 0xffff, g_renderPciId & 0xff);
    system.gpu = text;
    std::snprintf(text, sizeof(text), "%u.%u.%u.%u", unsigned(g_renderDriverVersion >> 48), unsigned(g_renderDriverVersion >> 32 & 0xffff),
                  unsigned(g_renderDriverVersion >> 16 & 0xffff), unsigned(g_renderDriverVersion & 0xffff));
    system.driver = d4r_share::driver_word("AMD", text);
    return system;
}

bool fsr_rr_runs(double now) { return now - g_fsrRrSeen.load(std::memory_order_relaxed) < 2; }

std::string line_of(const d4r_share::Result& result)
{
    char text[160];
    std::snprintf(text, sizeof(text), "%s%s, %ux%u -> %ux%u: %s ms (worst 1%%: %s ms)", result.key.preset.c_str(), result.key.fast ? " fast" : "",
                  result.key.rw, result.key.rh, result.key.ow, result.key.oh, d4r_share::milliseconds(result.median).c_str(),
                  d4r_share::milliseconds(result.worst).c_str());
    return text;
}

// The button: a one-time ticket from the site first, then the measurement. The mutex is held.
void start()
{
    if (g_share.starting || g_share.sampler.measuring(now_seconds())) return;
    if (fsr_rr_runs(now_seconds()))
    {
        g_share.status = kFsrRr;
        logf("share: %s", kFsrRr);
        return;
    }
    g_share.starting = true;
    g_share.status = "Asking the site...";
    std::thread([] {
        std::string answer;
        const unsigned code = post(site() + "/api/start", "{}", &answer);
        const std::string ticket = code == 200 ? d4r_share::ticket_of(answer) : std::string();
        std::lock_guard<std::mutex> lock(g_share.mutex);
        if (!g_share.starting) return; // "Delete my results" came in between
        g_share.starting = false;
        if (ticket.empty())
        {
            g_share.status = code == 429 ? "Not started: too many results from here for now. Please try again in ten minutes."
                                         : "Not started: the site did not answer. Please try again.";
            logf("share: %s (%u)", g_share.status.c_str(), code);
            return;
        }
        g_share.ticket = ticket;
        g_share.sampler.press(now_seconds());
    }).detach();
}

void send(d4r_share::Result result, std::string ticket)
{
    std::thread([result = std::move(result), ticket = std::move(ticket)]() mutable {
        const std::string line = line_of(result);
        std::string status;
        d4r_share::System system;
        {
            std::lock_guard<std::mutex> lock(g_share.mutex);
            load(g_share);
            if (!g_share.systemKnown) { g_share.system = find_system(); g_share.systemKnown = true; }
            system = g_share.system;
            if (system.gpu.empty() || system.driver.empty())
                status = "Not sent: D4R could not tell which card or driver this is.";
            else if (g_share.id.empty())
            {
                uint8_t bytes[16] = {};
                const std::string made = BCryptGenRandom(nullptr, bytes, sizeof(bytes), BCRYPT_USE_SYSTEM_PREFERRED_RNG) >= 0
                                             ? d4r_share::uuid_of(bytes) : std::string();
                if (!made.empty() && write_id(made))
                {
                    g_share.id = made;
                    g_share.code = code_of(made);
                }
                else
                    status = "Not sent: D4R could not save the ID you would need to delete it again.";
            }
            system.id = g_share.id;
        }
        if (status.empty())
        {
            unsigned answer = post(site() + "/api/results", d4r_share::json_of(system, result, ticket));
            if (answer == 400 && !result.stages.empty()) // a site from before the stages
            {
                result.stages.clear();
                answer = post(site() + "/api/results", d4r_share::json_of(system, result, ticket));
            }
            status = answer == 200 ? "Sent: " + line
                   : answer == 0   ? "Not sent: the site did not answer. Please try again."
                   : answer == 409 ? "Not sent: the site's ticket ran out. Please press the button again."
                   : answer == 422 ? "Not sent: the site does not know this card yet, or this model on it. Please tell us on GitHub."
                   : answer == 429 ? "Not sent: too many results from here for now. Please try again later."
                                   : "Not sent: the site answered " + std::to_string(answer) + ".";
        }
        logf("share: %s", status.c_str());
        std::lock_guard<std::mutex> lock(g_share.mutex);
        g_share.status = status;
    }).detach();
}

// Deletes everything under the ID and then forgets the ID.
void remove_results(const std::string& id)
{
    {
        std::lock_guard<std::mutex> lock(g_share.mutex);
        g_share.sampler.cancel();
        g_share.starting = false;
        g_share.status = "Deleting...";
    }
    std::thread([id] {
        const unsigned answer = post(site() + "/api/delete", "{\"id\":\"" + id + "\"}");
        logf("share: delete answered %u", answer);
        std::lock_guard<std::mutex> lock(g_share.mutex);
        g_share.status = answer == 200 ? "Deleted everything you sent." : "Not deleted: the site did not answer. Please try again.";
        if (answer != 200 || g_share.id != id) return;
        DeleteFileW(id_file().c_str());
        g_share.id.clear();
        g_share.code.clear();
    }).detach();
}

void open_page(const std::string& address)
{
    std::thread([url = widen(address)] { ShellExecuteW(nullptr, L"open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL); }).detach();
}

bool copy_text(const std::string& text)
{
    if (!OpenClipboard(nullptr)) return false;
    const std::wstring wide = widen(text);
    bool ok = false;
    if (const HGLOBAL memory = GlobalAlloc(GMEM_MOVEABLE, (wide.size() + 1) * sizeof(wchar_t)))
    {
        std::memcpy(GlobalLock(memory), wide.c_str(), (wide.size() + 1) * sizeof(wchar_t));
        GlobalUnlock(memory);
        EmptyClipboard();
        ok = SetClipboardData(CF_UNICODETEXT, memory) != nullptr;
        if (!ok) GlobalFree(memory);
    }
    CloseClipboard();
    return ok;
}
// Sends what was measured when its stages never came. The mutex is held.
void send_late(double now)
{
    while (auto result = g_share.sampler.late(now))
    {
        g_share.status = "Sending...";
        send(std::move(*result), g_share.ticket);
    }
}
} // namespace

void share_fsr_rr_frame() { g_fsrRrSeen.store(now_seconds(), std::memory_order_relaxed); }

d4r_share::Want share_wants(const char* preset, bool stages)
{
    if (preset == nullptr) return d4r_share::Want::Nothing;
    const double now = now_seconds();
    std::lock_guard<std::mutex> lock(g_share.mutex);
    development().frame(now);
    if (fsr_rr_runs(now))
    {
        if (g_share.sampler.measuring(now)) // switched on after the press
        {
            g_share.sampler.cancel();
            g_share.status = kFsrRr;
            logf("share: %s", kFsrRr);
        }
        return d4r_share::Want::Nothing;
    }
    send_late(now);
    return g_share.sampler.wants(preset, now, stages);
}

void share_sample(const char* preset, bool fast, uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh, double ms,
                  const char* const* stages, const double* stageMs, uint32_t stageCount)
{
    d4r_share::Stages parts;
    for (uint32_t i = 0; i < stageCount; ++i) parts.push_back({stages[i], stageMs[i]});
    std::optional<d4r_share::Result> result;
    std::string ticket;
    {
        std::lock_guard<std::mutex> lock(g_share.mutex);
        result = g_share.sampler.add({preset, fast, rw, rh, ow, oh}, ms, now_seconds(), parts);
        if (result) g_share.status = "Sending...";
        ticket = g_share.ticket;
    }
    if (result) send(*result, std::move(ticket));
}

void share_draw_tab(const OptiPluginApi* api)
{
    if (!OPTI_API_HAS(api, Button) || !OPTI_API_HAS(api, Text)) return;
    const double now = now_seconds();
    std::string id, code, status;
    bool measuring = false;
    {
        std::lock_guard<std::mutex> lock(g_share.mutex);
        load(g_share);
        development();
        send_late(now);
        if (g_share.sampler.gave_up(now)) g_share.status = "Nothing to send: no DLSS model was running.";
        measuring = g_share.sampler.measuring(now);
        id = g_share.id; code = g_share.code;
        status = measuring ? "Measuring for about 15 seconds. You can close the menu and keep playing." : g_share.status;
    }
    if (OPTI_API_HAS(api, Section)) api->Section("Share Performance");
    if (api->Button("Share my DLSS times"))
    {
        std::lock_guard<std::mutex> lock(g_share.mutex);
        start();
    }
    if (OPTI_API_HAS(api, ItemTooltip))
        api->ItemTooltip("Measures the DLSS model that is running now for about 15 seconds and sends the result once to "
                         "d4r.ayois.gay, for a public table per card.\n\n"
                         "Sent: D4R's version, Windows or Linux, your card and driver, the model, the resolutions, the GPU time "
                         "in total and per stage, and a random ID made the first time you press this.\n"
                         "Not sent: the game, your name, files or serial numbers.\n\n"
                         "Pressing it again replaces your earlier result for the same model and resolution.");
    if (OPTI_API_HAS(api, SameLine)) api->SameLine();
    if (api->Button("Privacy")) open_page(site() + "/privacy");
    if (OPTI_API_HAS(api, ItemTooltip)) api->ItemTooltip("Opens the page that says what is stored and how to delete it.");
    if (OPTI_API_HAS(api, TextDisabled))
        api->TextDisabled(status.empty() ? "Nothing is measured or sent unless you press the button." : status.c_str());
    if (id.empty()) return;

    const std::string report = site() + "/" + code;
    api->Text(("Your report: " + report).c_str());
    if (api->Button("Open my report")) open_page(report);
    if (OPTI_API_HAS(api, SameLine)) api->SameLine();
    if (api->Button("Copy link"))
    {
        const bool copied = copy_text(report);
        std::lock_guard<std::mutex> lock(g_share.mutex);
        g_share.status = copied ? "Link copied." : "Could not copy the link.";
    }
    if (OPTI_API_HAS(api, SameLine)) api->SameLine();
    if (api->Button("Delete my results")) remove_results(id);
}
