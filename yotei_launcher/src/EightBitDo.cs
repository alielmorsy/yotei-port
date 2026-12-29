using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace Yotei;

/// Buttons and sticks of an 8BitDo Ultimate 2C over its own HID reports (the same layout SDL reads in DInput mode).
sealed class EightBitDo
{
    readonly object gate = new();
    SafeFileHandle? device;
    int inputSize;
    bool wireless;
    string model = "8BitDo Ultimate 2C";
    (PadState State, PadInput Input)? current;

    public bool Open => device != null;
    public void Close() { lock (gate) { device?.Dispose(); device = null; current = null; } }

    /// "over" is asked last: the emulator may own the controller by now.
    public void Find(Func<bool> over)
    {
        HidD_GetHidGuid(out var hid);
        var set = SetupDiGetClassDevs(ref hid, null, IntPtr.Zero, 0x12);
        try
        {
            var item = new InterfaceData { size = Marshal.SizeOf<InterfaceData>() };
            for (uint i = 0; SetupDiEnumDeviceInterfaces(set, IntPtr.Zero, ref hid, i, ref item); i++)
            {
                var detail = new InterfaceDetail { size = 8 };
                if (!SetupDiGetDeviceInterfaceDetail(set, ref item, ref detail, 1024, out _, IntPtr.Zero)) continue;
                var path = detail.path.ToLowerInvariant();
                if (path.IndexOf("2dc8", StringComparison.Ordinal) < 0) continue;
                var handle = CreateFile(detail.path, 0x80000000, 3, IntPtr.Zero, 3, 0x40000000, IntPtr.Zero);
                if (handle.IsInvalid) { handle.Dispose(); continue; }
                var id = new Attributes { size = Marshal.SizeOf<Attributes>() };
                // 0x301C is the 2.4G dongle in DInput mode, 0x301D a cable in the same mode.
                if (HidD_GetAttributes(handle, ref id) && id.vendor == 0x2DC8 && (id.product == 0x301C || id.product == 0x301D)
                    && HidD_GetPreparsedData(handle, out var parsed))
                {
                    HidP_GetCaps(parsed, out var caps);
                    HidD_FreePreparsedData(parsed);
                    if (caps.usagePage == 1 && caps.usage == 5)
                    {
                        inputSize = Math.Max(10, (int)caps.input);
                        wireless = id.product == 0x301C;
                        model = wireless ? "8BitDo Ultimate 2C (2.4G)" : "8BitDo Ultimate 2C (USB)";
                        lock (gate)
                        {
                            if (over()) { handle.Dispose(); return; }
                            // The dongle only sends a report when something changes, so start from the resting state.
                            current = (new PadState(model, null, false, wireless, false, false) { Readable = true }, PadInput.Nothing);
                            device = handle;
                        }
                        return;
                    }
                }
                handle.Dispose();
            }
        }
        finally { SetupDiDestroyDeviceInfoList(set); }
    }

    static readonly PadButtons[] Dpad =
    [
        PadButtons.DpadUp, PadButtons.DpadUp | PadButtons.DpadRight, PadButtons.DpadRight, PadButtons.DpadRight | PadButtons.DpadDown,
        PadButtons.DpadDown, PadButtons.DpadDown | PadButtons.DpadLeft, PadButtons.DpadLeft, PadButtons.DpadLeft | PadButtons.DpadUp,
    ];

    /// The present state, or null when the controller does not answer any more.
    public (PadState State, PadInput Input)? Read()
    {
        var open = device;
        if (open == null) return null;
        var report = new byte[inputSize];
        // Take every report waiting now and keep the newest; without one the last state still stands.
        var count = ReadReport(open, report);
        if (count < 0) return null;
        while (count >= 10)
        {
            current = Decode(report, wireless, model);
            count = ReadReport(open, report);
            if (count < 0) return null;
        }
        return current;
    }

    public static (PadState, PadInput) Decode(byte[] report, bool wireless, string model)
    {
        var down = PadButtons.None;
        var face = report[1];
        if ((face & 0x01) != 0) down |= PadButtons.South;
        if ((face & 0x02) != 0) down |= PadButtons.East;
        if ((face & 0x04) != 0) down |= PadButtons.LeftPaddle1;  // L4
        if ((face & 0x08) != 0) down |= PadButtons.West;
        if ((face & 0x10) != 0) down |= PadButtons.North;
        if ((face & 0x20) != 0) down |= PadButtons.RightPaddle1; // R4
        if ((face & 0x40) != 0) down |= PadButtons.LeftShoulder;
        if ((face & 0x80) != 0) down |= PadButtons.RightShoulder;
        var middle = report[2];
        if ((middle & 0x04) != 0) down |= PadButtons.Back;
        if ((middle & 0x08) != 0) down |= PadButtons.Start;
        if ((middle & 0x10) != 0) down |= PadButtons.Guide;
        if ((middle & 0x20) != 0) down |= PadButtons.LeftStick;
        if ((middle & 0x40) != 0) down |= PadButtons.RightStick;
        if (report[3] < 8) down |= Dpad[report[3]];
        var left = report[9];
        var right = report[8];
        if (left > 100) down |= PadButtons.LeftTrigger;
        if (right > 100) down |= PadButtons.RightTrigger;
        static double Axis(int value) => Math.Round((value - 127.5) / 127.5, 2);
        return (new PadState(model, null, false, wireless, false, false) { Readable = true },
            new PadInput(down, Axis(report[4]), Axis(report[5]), Axis(report[6]), Axis(report[7]), left, right));
    }

    // A read of what is waiting now: 0 bytes when nothing is, -1 when the controller is gone.
    int ReadReport(SafeFileHandle handle, byte[] data)
    {
        using var done = new ManualResetEvent(false);
        var pin = GCHandle.Alloc(data, GCHandleType.Pinned);
        var state = Marshal.AllocHGlobal(Marshal.SizeOf<NativeOverlapped>());
        try
        {
            Marshal.StructureToPtr(new NativeOverlapped { EventHandle = done.SafeWaitHandle.DangerousGetHandle() }, state, false);
            var ok = ReadFile(handle, pin.AddrOfPinnedObject(), data.Length, IntPtr.Zero, state);
            if (!ok && Marshal.GetLastWin32Error() != 997) return -1;
            var timedOut = !ok && !done.WaitOne(0);
            if (timedOut) CancelIoEx(handle, state);
            var finished = GetOverlappedResult(handle, state, out var count, true);
            if (finished && count > 0) return count;
            return timedOut ? 0 : -1;
        }
        catch (ObjectDisposedException) { return -1; }
        finally { Marshal.FreeHGlobal(state); pin.Free(); }
    }

    [StructLayout(LayoutKind.Sequential)] struct InterfaceData { public int size; public Guid cls; public int flags; public IntPtr reserved; }
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct InterfaceDetail { public int size; [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 510)] public string path; }
    [StructLayout(LayoutKind.Sequential)] struct Attributes { public int size; public ushort vendor, product, version; }
    [StructLayout(LayoutKind.Sequential)]
    struct Caps { public ushort usage, usagePage, input, output, feature; [MarshalAs(UnmanagedType.ByValArray, SizeConst = 27)] public ushort[] rest; }
    [DllImport("hid.dll")] static extern void HidD_GetHidGuid(out Guid guid);
    [DllImport("hid.dll")] [return: MarshalAs(UnmanagedType.U1)] static extern bool HidD_GetAttributes(SafeFileHandle h, ref Attributes a);
    [DllImport("hid.dll")] [return: MarshalAs(UnmanagedType.U1)] static extern bool HidD_GetPreparsedData(SafeFileHandle h, out IntPtr data);
    [DllImport("hid.dll")] [return: MarshalAs(UnmanagedType.U1)] static extern bool HidD_FreePreparsedData(IntPtr data);
    [DllImport("hid.dll")] static extern int HidP_GetCaps(IntPtr data, out Caps caps);
    [DllImport("setupapi.dll", CharSet = CharSet.Unicode)] static extern IntPtr SetupDiGetClassDevs(ref Guid cls, string? e, IntPtr w, int flags);
    [DllImport("setupapi.dll")] static extern bool SetupDiEnumDeviceInterfaces(IntPtr set, IntPtr info, ref Guid cls, uint index, ref InterfaceData data);
    [DllImport("setupapi.dll", CharSet = CharSet.Unicode)] static extern bool SetupDiGetDeviceInterfaceDetail(IntPtr set, ref InterfaceData data, ref InterfaceDetail detail, int size, out int need, IntPtr info);
    [DllImport("setupapi.dll")] static extern bool SetupDiDestroyDeviceInfoList(IntPtr set);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)] static extern SafeFileHandle CreateFile(string name, uint access, uint share, IntPtr sec, uint how, uint flags, IntPtr template);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool ReadFile(SafeFileHandle h, IntPtr data, int size, IntPtr got, IntPtr state);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool GetOverlappedResult(SafeFileHandle h, IntPtr state, out int got, bool wait);
    [DllImport("kernel32.dll")] static extern bool CancelIoEx(SafeFileHandle h, IntPtr state);
}
