// The parts of windows/driver_profile.h that need no GPU: which engine and project name a game is registered with.
#include "windows/driver_profile.h"
#include <cstdio>

using namespace d4r_driver_profile;
static int failures = 0;
static void expect(const std::wstring& got, const wchar_t* want, const char* what)
{
    if (got == want) return;
    ++failures;
    std::printf("%s: got '%ls', want '%ls'\n", what, got.c_str(), want);
}

int main()
{
    expect(engine_name(1, "5.7"), L"UnrealEngine5.7", "Unreal 5.7");
    expect(engine_name(1, "4.27.2"), L"UnrealEngine4.27", "Unreal with a patch number");
    expect(engine_name(2, "2022.3"), L"", "Unity");
    expect(engine_name(0, "1.0"), L"", "a custom engine");
    expect(engine_name(1, ""), L"", "no version");
    expect(engine_name(1, nullptr), L"", "null version");
    expect(project_name(L"C:\\Games\\Foo\\Foo\\Binaries\\Win64\\Foo-Win64-Shipping.exe", L"", L"UnrealEngine"), L"Foo", "shipping name");
    expect(project_name(L"D:\\X\\Bar\\Binaries\\Win64\\Game.exe", L"", L""), L"Bar", "project folder");
    expect(project_name(L"D:\\X\\Bar\\Binaries\\WinGDK\\Bar-WinGDK-Shipping.exe", L"", L""), L"Bar", "GDK build");
    expect(project_name(L"C:\\PBZ\\platform\\steam\\PBZ.exe",
                        L"\"C:\\PBZ\\steam\\..\\platform\\steam\\PBZ.exe\" ProjectPBZ -basedir=\"C:\\PBZ\\steam\\../ProjectPBZ/Binaries/Win64\"",
                        L"ProjectPBZ"), L"ProjectPBZ", "a launcher's command line");
    expect(project_name(L"C:\\PBZ\\platform\\steam\\PBZ.exe", L"PBZ.exe", L"ProjectPBZ"), L"ProjectPBZ", "version resource");
    expect(project_name(L"C:\\Engine\\Binaries\\Win64\\Baz.exe", L"", L"UnrealEngine"), L"", "the engine's own folder and name");
    expect(project_name(L"C:\\Some\\game.exe", L"game.exe", L"game.exe"), L"", "a file name as the internal name");
    expect(project_name(L"game.exe", L"", L""), L"", "nothing to go by");
    std::printf(failures ? "driver_profile: %d failed\n" : "driver_profile: ok\n", failures);
    return failures != 0;
}
