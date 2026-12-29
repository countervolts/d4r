using System.Runtime.InteropServices;
using System.Text.RegularExpressions;

namespace D4RInstaller;

internal enum RdnaGeneration
{
    Unknown,
    Older,
    Rdna1,
    Rdna2,
    Rdna3,
    Rdna35,
    Rdna4
}

internal sealed record GpuInfo(
    RdnaGeneration Generation,
    string Label,
    string Name,
    uint VendorId,
    uint DeviceId,
    ulong DedicatedVramBytes,
    int AmdAdapterCount,
    string? ArchHint)
{
    public bool SupportsNativeD3d12 => Generation is RdnaGeneration.Rdna3 or RdnaGeneration.Rdna35 or RdnaGeneration.Rdna4;
    public bool IsZLUDAOnly => Generation == RdnaGeneration.Rdna2;
    public bool IsUnsupported => Generation is RdnaGeneration.Rdna1 or RdnaGeneration.Older;
    public string PciIdText => $"0x{VendorId:X4}:0x{DeviceId:X4}";
    public string ShortModelName
    {
        get
        {
            string n = Name ?? "";
            n = Regex.Replace(n, @"^AMD\s+", "", RegexOptions.IgnoreCase);
            n = Regex.Replace(n, @"^Radeon\s*(\(TM\)|™)?\s*", "", RegexOptions.IgnoreCase);
            n = Regex.Replace(n, @"\s+Graphics$", "", RegexOptions.IgnoreCase);
            return n.Trim();
        }
    }
    public string DisplayLabel =>
        string.IsNullOrEmpty(ShortModelName) ? Label : $"{Label} {ShortModelName}";
    public string TooltipText =>
        string.IsNullOrEmpty(ArchHint)
            ? $"{Name} ({PciIdText})"
            : $"{Name} · {ArchHint} ({PciIdText})";
}

internal static partial class GpuDetector
{
    private const uint AmdVendorId = 0x1002;
    private const uint DxgiAdapterFlagSoftware = 2;
    private const int DxgiErrorNotFound = unchecked((int)0x887A0002);

    [ComImport]
    [Guid("770aae78-f26f-4dba-a829-253c83d1b387")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IDXGIFactory1
    {
        // IDXGIObject
        void SetPrivateData(ref Guid name, uint dataSize, IntPtr data);
        void SetPrivateDataInterface(ref Guid name, IntPtr unknown);
        void GetPrivateData(ref Guid name, ref uint dataSize, IntPtr data);
        void GetParent(ref Guid riid, out IntPtr parent);
        // IDXGIFactory
        [PreserveSig] int EnumAdapters(uint adapter, out IntPtr ppAdapter);
        void MakeWindowAssociation(IntPtr windowHandle, uint flags);
        void GetWindowAssociation(out IntPtr windowHandle);
        void CreateSwapChain(IntPtr device, IntPtr desc, out IntPtr swapChain);
        void CreateSoftwareAdapter(IntPtr module, out IntPtr adapter);
        // IDXGIFactory1
        [PreserveSig] int EnumAdapters1(uint adapter, out IDXGIAdapter1? ppAdapter);
        [PreserveSig] int IsCurrent();
    }

    [ComImport]
    [Guid("29038f61-3839-4626-91fd-086879011a05")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IDXGIAdapter1
    {
        // IDXGIObject
        void SetPrivateData(ref Guid name, uint dataSize, IntPtr data);
        void SetPrivateDataInterface(ref Guid name, IntPtr unknown);
        void GetPrivateData(ref Guid name, ref uint dataSize, IntPtr data);
        void GetParent(ref Guid riid, out IntPtr parent);
        // IDXGIAdapter
        [PreserveSig] int EnumOutputs(uint output, out IntPtr ppOutput);
        [PreserveSig] int GetDesc(out IntPtr desc);
        [PreserveSig] int CheckInterfaceSupport(ref Guid interfaceName, out long umdVersion);
        // IDXGIAdapter1
        [PreserveSig] int GetDesc1(out DXGI_ADAPTER_DESC1 desc);
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct DXGI_ADAPTER_DESC1
    {
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)]
        public string Description;
        public uint VendorId;
        public uint DeviceId;
        public uint SubSysId;
        public uint Revision;
        public UIntPtr DedicatedVideoMemory;
        public UIntPtr DedicatedSystemMemory;
        public UIntPtr SharedSystemMemory;
        public long AdapterLuid;
        public uint Flags;
    }

    [DllImport("dxgi.dll", ExactSpelling = true)]
    private static extern int CreateDXGIFactory1(ref Guid riid, out IDXGIFactory1? ppFactory);

    public static GpuInfo? DetectPrimaryAmd()
    {
        IDXGIFactory1? factory = null;
        try
        {
            Guid factoryGuid = typeof(IDXGIFactory1).GUID;
            if (CreateDXGIFactory1(ref factoryGuid, out factory) != 0 || factory == null)
                return null;

            var amdAdapters = new List<(string Name, uint Vendor, uint Device, ulong Vram, RdnaGeneration Gen, string? Arch)>();

            for (uint i = 0; ; i++)
            {
                int hr = factory.EnumAdapters1(i, out IDXGIAdapter1? adapter);
                if (hr == DxgiErrorNotFound || adapter == null)
                    break;
                try
                {
                    if (hr == 0 && adapter.GetDesc1(out DXGI_ADAPTER_DESC1 desc) == 0)
                    {
                        if ((desc.Flags & DxgiAdapterFlagSoftware) != 0)
                            continue;
                        if (desc.VendorId != AmdVendorId)
                            continue;

                        string name = (desc.Description ?? "").Trim();
                        ulong vram = desc.DedicatedVideoMemory.ToUInt64();
                        var (gen, arch) = ClassifyAmd(desc.DeviceId, name);
                        amdAdapters.Add((name, desc.VendorId, desc.DeviceId, vram, gen, arch));
                    }
                }
                finally
                {
                    Marshal.ReleaseComObject(adapter);
                }
            }

            if (amdAdapters.Count == 0)
                return null;

            // Prefer the dedicated AMD GPU with the most dedicated VRAM (matches build_engine_models.py);
            // break ties by newer RDNA generation.
            var best = amdAdapters
                .OrderByDescending(a => a.Vram)
                .ThenByDescending(a => (int)a.Gen)
                .First();

            return new GpuInfo(
                best.Gen,
                LabelFor(best.Gen),
                best.Name,
                best.Vendor,
                best.Device,
                best.Vram,
                amdAdapters.Count,
                best.Arch);
        }
        catch
        {
            return null;
        }
        finally
        {
            if (factory != null)
                Marshal.ReleaseComObject(factory);
        }
    }

    public static string LabelFor(RdnaGeneration gen) => gen switch
    {
        RdnaGeneration.Rdna4 => "RDNA4",
        RdnaGeneration.Rdna35 => "RDNA3.5",
        RdnaGeneration.Rdna3 => "RDNA3",
        RdnaGeneration.Rdna2 => "RDNA2",
        RdnaGeneration.Rdna1 => "RDNA1",
        RdnaGeneration.Older => "GCN / Pre-RDNA",
        _ => "RDNA"
    };

    public static (RdnaGeneration Gen, string? Arch) ClassifyAmd(uint deviceId, string name)
    {
        // RDNA 4 (Navi 44 / Navi 48)
        if (deviceId == 0x7590) return (RdnaGeneration.Rdna4, "gfx1200");
        if (deviceId is 0x7550 or 0x7551) return (RdnaGeneration.Rdna4, "gfx1201");
        if (deviceId is >= 0x7550 and <= 0x75BF) return (RdnaGeneration.Rdna4, "gfx120x");

        // RDNA 3.5 APUs (Strix Point / Strix Halo / Krackan Point)
        if (deviceId == 0x150E) return (RdnaGeneration.Rdna35, "gfx1150");
        if (deviceId == 0x1586) return (RdnaGeneration.Rdna35, "gfx1151");
        if (deviceId == 0x1114) return (RdnaGeneration.Rdna35, "gfx1152");

        // RDNA 3 (Navi 31/32/33 + Phoenix / Hawk Point APUs)
        if (deviceId is >= 0x7440 and <= 0x745F) return (RdnaGeneration.Rdna3, "gfx1100");
        if (deviceId is >= 0x7460 and <= 0x747F) return (RdnaGeneration.Rdna3, "gfx1101");
        if (deviceId is >= 0x7480 and <= 0x749F) return (RdnaGeneration.Rdna3, "gfx1102");
        if (deviceId is 0x15BF or 0x15C8 or 0x1900 or 0x1901) return (RdnaGeneration.Rdna3, "gfx1103");

        // RDNA 2 (Navi 21/22/23/24 + Van Gogh / Steam Deck / Rembrandt / Mendocino / Raphael)
        if (deviceId is >= 0x73A0 and <= 0x73BF) return (RdnaGeneration.Rdna2, "gfx1030");
        if (deviceId is >= 0x73C0 and <= 0x73DF) return (RdnaGeneration.Rdna2, "gfx1031");
        if (deviceId is >= 0x73E0 and <= 0x73FF) return (RdnaGeneration.Rdna2, "gfx1032");
        if (deviceId is >= 0x7420 and <= 0x743F) return (RdnaGeneration.Rdna2, "gfx1034");
        if (deviceId is 0x163F or 0x1435) return (RdnaGeneration.Rdna2, "gfx1033");
        if (deviceId == 0x1681) return (RdnaGeneration.Rdna2, "gfx1035");
        if (deviceId is 0x1506 or 0x164E or 0x13C0) return (RdnaGeneration.Rdna2, "gfx1036");

        // RDNA 1 (Navi 10 / 12 / 14)
        if (deviceId is >= 0x7310 and <= 0x731F) return (RdnaGeneration.Rdna1, "gfx1010");
        if (deviceId is >= 0x7360 and <= 0x736F) return (RdnaGeneration.Rdna1, "gfx1011");
        if (deviceId is >= 0x7340 and <= 0x734F) return (RdnaGeneration.Rdna1, "gfx1012");

        // Name-based fallback for newly released SKUs or mobile variants
        if (!string.IsNullOrEmpty(name))
        {
            if (Rdna4NameRegex().IsMatch(name)) return (RdnaGeneration.Rdna4, null);
            if (Rdna35NameRegex().IsMatch(name)) return (RdnaGeneration.Rdna35, null);
            if (Rdna3NameRegex().IsMatch(name)) return (RdnaGeneration.Rdna3, null);
            if (Rdna2NameRegex().IsMatch(name)) return (RdnaGeneration.Rdna2, null);
            if (Rdna1NameRegex().IsMatch(name)) return (RdnaGeneration.Rdna1, null);
        }

        return (RdnaGeneration.Older, null);
    }

    [GeneratedRegex(@"\b(RX\s*90\d0|R9700|RDNA\s*4)\b", RegexOptions.IgnoreCase)]
    private static partial Regex Rdna4NameRegex();

    [GeneratedRegex(@"\b(8\d0M|80[456]0S|Strix|Krackan|RDNA\s*3\.5)\b", RegexOptions.IgnoreCase)]
    private static partial Regex Rdna35NameRegex();

    [GeneratedRegex(@"\b(RX\s*7\d{3}|W7\d{3}|7[4689]0M|RDNA\s*3)\b", RegexOptions.IgnoreCase)]
    private static partial Regex Rdna3NameRegex();

    [GeneratedRegex(@"\b(RX\s*6\d{3}|W6\d{3}|6[168]0M|RDNA\s*2)\b", RegexOptions.IgnoreCase)]
    private static partial Regex Rdna2NameRegex();

    [GeneratedRegex(@"\b(RX\s*5\d{3}|W5\d{3}|RDNA\s*1)\b", RegexOptions.IgnoreCase)]
    private static partial Regex Rdna1NameRegex();
}
