using System.Runtime.InteropServices;

namespace Yotei;

/// Battery null: this controller does not report it.
public sealed record PadState(string Name, int? Battery, bool Charging, bool Wireless, bool HasLight, bool CanShake)
{
    public const string Xbox = "Xbox controller", Other = "Controller";
    /// A DualSense has a name of its own, the others are only a kind.
    public string Title => Name switch { Xbox => Tr("pad.xbox"), Other => Tr("pad.other"), _ => Name };
    public string Power => Battery is { } battery ? Tr(Charging ? "pad.charging" : "pad.battery", battery) : "";
    /// Some controllers can be read here without having rumble over their own reports.
    public bool Readable { get; init; }
    public bool CanRead => CanShake || Readable;
}
/// Sticks go from -1 to 1, down and right are positive.
public sealed record PadInput(PadButtons Down, double LeftX, double LeftY, double RightX, double RightY, byte L2 = 0, byte R2 = 0)
{
    public static readonly PadInput Nothing = new(PadButtons.None, 0, 0, 0, 0);
}

/// Finds the player's controller: a DualSense by its own protocol, Xbox style ones through XInput, any other one only as "there is one". The events come from its own thread.
public sealed class Pads : IDisposable
{
    public event Action<PadState?>? Changed;
    public event Action<PadInput>? Input;

    internal event Action<PadButtons, PadButtons>? ButtonsChanged;
    readonly object lifecycle = new();
    readonly DualSense sony = new();
    readonly AutoResetEvent wake = new(false);
    Thread? thread;
    CancellationTokenSource? end;
    volatile bool live, navigating;
    bool disposed;
    uint slot = None;
    string? pendingLight;
    int pendingRumble = -1;
    int stream;
    const uint None = uint.MaxValue;

    // Request a fresh first sample when the page, focus or controller changes.
    public bool Live { get => live; set { live = value; ResetStream(); } }
    internal bool Navigating { get => navigating; set { navigating = value; ResetStream(); } }
    void ResetStream() { Interlocked.Increment(ref stream); wake.Set(); }

    public void Start()
    {
        lock (lifecycle)
        {
            if (disposed || thread is { IsAlive: true }) return;
            end?.Dispose();
            end = new();
            var over = end.Token;
            thread = new Thread(() => Loop(over)) { IsBackground = true };
            thread.Start();
        }
    }

    /// Release the controller before starting the game. Only the worker touches device handles.
    public void Stop()
    {
        lock (lifecycle)
        {
            if (thread == null) return;
            end!.Cancel();
            wake.Set();
            if (!thread.Join(2500)) return;
            thread = null;
            end.Dispose();
            end = null;
        }
    }
    public void Dispose()
    {
        lock (lifecycle)
        {
            if (disposed) return;
            disposed = true;
            Stop();
            if (thread == null) wake.Dispose();
        }
    }

    void Loop(CancellationToken over)
    {
        var until = 0L;
        PadState? state = null;
        PadInput? input = null;
        var lastStream = -1;
        PadButtons? prior = null;
        var first = true;
        var look = 0L;
        try
        {
            while (!over.IsCancellationRequested)
            {
                var currentStream = Volatile.Read(ref stream);
                (PadState State, PadInput Input)? now = null;
                try
                {
                    var search = Environment.TickCount64 >= look;
                    if (search) look = Environment.TickCount64 + 3000;
                    if (!sony.Open && search) sony.Find(() => over.IsCancellationRequested);
                    if (sony.Open && (now = sony.Read()) == null) sony.Close();
                    if (now == null) now = Xbox(search) ?? Other(search);
                }
                catch (Exception e) when (e is IOException or ObjectDisposedException) { sony.Close(); }
                if (over.IsCancellationRequested) break;
                if (first || now?.State != state)
                {
                    if (state?.Name != now?.State.Name) { input = null; prior = null; }
                    Changed?.Invoke(state = now?.State);
                }
                first = false;
                if (currentStream != lastStream) { input = null; lastStream = currentStream; }
                var next = now?.Input ?? PadInput.Nothing;
                if (currentStream == Volatile.Read(ref stream))
                {
                    if (navigating && prior is { } before && before != next.Down) ButtonsChanged?.Invoke(before, next.Down);
                    prior = navigating ? next.Down : null;
                    if (live && next != input) Input?.Invoke(next);
                    input = next;
                }

                // Collapse bursts from the hue slider. A second test extends the current pulse.
                if (Interlocked.Exchange(ref pendingLight, null) is { } colour) sony.SetLight(colour);
                var power = Interlocked.Exchange(ref pendingRumble, -1);
                if (power >= 0)
                {
                    Shake(power / 100.0);
                    until = power > 0 ? Environment.TickCount64 + 500 : 0;
                }
                if (until > 0 && Environment.TickCount64 >= until) { Shake(0); until = 0; }
                var delay = state == null ? 100 : live ? 12 : navigating ? 24 : 3000;
                if (until > 0) delay = Math.Min(delay, (int)Math.Max(0, until - Environment.TickCount64));
                wake.WaitOne(delay);
            }
        }
        finally
        {
            if (until > 0) Shake(0);
            pendingRumble = -1;
            sony.Close();
            slot = None;
        }
    }

    public void SetLight(string color)
    {
        lock (lifecycle)
        {
            if (disposed) return;
            Interlocked.Exchange(ref pendingLight, color);
            wake.Set();
        }
    }

    public void Rumble(double power)
    {
        lock (lifecycle)
        {
            if (disposed || thread == null || end!.IsCancellationRequested) return;
            Interlocked.Exchange(ref pendingRumble, (int)Math.Clamp(power, 0, 100));
            wake.Set();
        }
    }

    void Shake(double strength)
    {
        if (sony.Open) { sony.Shake(strength); return; }
        var motors = new Motors { low = (ushort)(strength * 65535), high = (ushort)(strength * 65535) };
        if (slot != None) XInputSetState(slot, ref motors);
    }

    // ---- Xbox style ----
    static readonly PadButtons[] XBits =
    [
        PadButtons.DpadUp, PadButtons.DpadDown, PadButtons.DpadLeft, PadButtons.DpadRight, PadButtons.Start, PadButtons.Back, PadButtons.LeftStick, PadButtons.RightStick,
        PadButtons.LeftShoulder, PadButtons.RightShoulder, PadButtons.None, PadButtons.None, PadButtons.South, PadButtons.East, PadButtons.West, PadButtons.North,
    ];

    (PadState, PadInput)? Xbox(bool search)
    {
        // Asking an empty slot is slow, so only look for a new one now and then.
        for (uint i = slot != None ? slot : 0; i < 4 && (slot != None || search); i++)
        {
            if (XInputGetState(i, out var x) != 0) { slot = None; continue; }
            slot = i;
            var down = PadButtons.None;
            for (var b = 0; b < 16; b++) if ((x.buttons & 1 << b) != 0) down |= XBits[b];
            if (x.left > 100) down |= PadButtons.LeftTrigger;
            if (x.right > 100) down |= PadButtons.RightTrigger;
            static double Axis(int v) => Math.Round(v / 32768.0, 2);
            return (new(PadState.Xbox, null, false, false, false, true), new(down, Axis(x.lx), -Axis(x.ly), Axis(x.rx), -Axis(x.ry), x.left, x.right));
        }
        return null;
    }

    // ---- anything else: DirectInput / legacy Windows joystick (joyGetPosEx) ----
    // Some keyboards and wheels also report as a game controller, so it only counts once a button was pressed.
    int other = -1, filled; // filled: one bit for each place that had something at the last search. Asking an empty one takes 8 ms.
    JoyCaps otherCaps; int otherCapsId = -1;
    (PadState, PadInput)? Other(bool search)
    {
        for (var i = 0; i < 4; i++)
        {
            if (!search && (filled & 1 << i) == 0) continue;
            var joy = new Joy { size = Marshal.SizeOf<Joy>(), flags = JoyAll };
            if (joyGetPosEx(i, ref joy) != 0) { filled &= ~(1 << i); if (other == i) { other = -1; otherCapsId = -1; } continue; }
            filled |= 1 << i;
            if (other != i && joy.buttons == 0) continue;
            other = i;
            if (otherCapsId != i)
            {
                otherCaps = new JoyCaps { name = new string('\0', 32), regKey = new string('\0', 32), oemVxD = new string('\0', 260) };
                otherCapsId = joyGetDevCaps(i, ref otherCaps, Marshal.SizeOf<JoyCaps>()) == 0 ? i : -1;
            }
            return DInput.Decode(joy, otherCapsId == i ? otherCaps : default);
        }
        return null;
    }

    [StructLayout(LayoutKind.Sequential)] struct XState { public uint packet; public ushort buttons; public byte left, right; public short lx, ly, rx, ry; }
    [StructLayout(LayoutKind.Sequential)] struct Motors { public ushort low, high; }
    [StructLayout(LayoutKind.Sequential)]
    internal struct Joy { public int size, flags, x, y, z, r, u, v, buttons, number, pov, a, b; }
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    internal struct JoyCaps
    {
        // Full JOYCAPSW (728 bytes on x64): joyGetDevCapsW only accepts sizeof(JOYCAPS) or sizeof(JOYCAPS2).
        public ushort mid, pid;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 32)] public string name;
        public int xmin, xmax, ymin, ymax, zmin, zmax, numButtons, periodMin, periodMax,
            rmin, rmax, umin, umax, vmin, vmax, wCaps, maxAxes, numAxes, maxButtons;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 32)] public string regKey;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 260)] public string oemVxD;
    }
    const int JoyAll = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80; // X Y Z R U V POV buttons
    [DllImport("xinput1_4.dll")] static extern uint XInputGetState(uint slot, out XState state);
    [DllImport("xinput1_4.dll")] static extern uint XInputSetState(uint slot, ref Motors motors);
    [DllImport("winmm.dll")] static extern int joyGetPosEx(int id, ref Joy info);
    [DllImport("winmm.dll", CharSet = CharSet.Unicode, EntryPoint = "joyGetDevCapsW")] static extern int joyGetDevCaps(int id, ref JoyCaps caps, int size);
}

/// Reads DirectInput / legacy Windows joystick samples through joyGetPosEx.
/// WinMM gives only numbered buttons and numbered axes, so only devices with a known VID/PID layout are read:
/// an unknown pad reports no input rather than guessed bindings that would be saved under the wrong button.
/// Known pads are readable without rumble (CanRead vs CanShake).
static class DInput
{
    // 8BitDo Ultimate 2C in DInput mode: 2.4G dongle 0x301C, USB cable 0x301D and Bluetooth 0x301B.
    // Button order from SDL's 8BitDo driver: SDL_hidapi_8bitdo.c, HIDAPI_Driver8BitDo_Handle2CStatePacket
    // reads report bits 0x04 as L4 and 0x20 as R4. Windows DirectInput exposes that as
    // b0 A, b1 B, b2 L4, b3 X, b4 Y, b5 R4, b6 LB, b7 RB, b8 L2, b9 R2, b10 Back, b11 Start, b12 Guide, b13 L3, b14 R3.
    // L2/R2 are digital buttons on these pads, so triggers come only from the table, never from an axis.
    // The 2C has no rumble in DInput mode, so these are read but not shaken here.
    static readonly PadButtons[] EightBitDo2C =
    [
        PadButtons.South, PadButtons.East, PadButtons.LeftPaddle1, PadButtons.West, PadButtons.North, PadButtons.RightPaddle1,
        PadButtons.LeftShoulder, PadButtons.RightShoulder, PadButtons.LeftTrigger, PadButtons.RightTrigger,
        PadButtons.Back, PadButtons.Start, PadButtons.Guide, PadButtons.LeftStick, PadButtons.RightStick,
    ];

    // A small table instead of one HID reader per controller: vid/pid -> button order. Add new devices here.
    static PadButtons[]? Known(uint vendor, uint product) => (vendor, product) switch
    {
        (0x2DC8, 0x301C) => EightBitDo2C, // 8BitDo Ultimate 2C, 2.4G dongle in DInput mode
        (0x2DC8, 0x301D) => EightBitDo2C, // 8BitDo Ultimate 2C, USB cable in DInput mode
        (0x2DC8, 0x301B) => EightBitDo2C, // 8BitDo Ultimate 2C, Bluetooth in DInput mode
        _ => null,
    };

    const int Center = 32767; // A missing stick axis rests here, never at 0 (which would read as -1).

    /// Decodes one joyGetPosEx sample. caps is JOYCAPS (wCaps: HASR=2, HASU=4, HASV=8, HASPOV=0x10; wMid/wPid identify the pad).
    /// Axes are 0..65535 with stick centre ~32767. Unknown VID/PID returns PadInput.Nothing.
    public static (PadState, PadInput) Decode(Pads.Joy joy, Pads.JoyCaps caps)
    {
        var state = new PadState(PadState.Other, null, false, false, false, false);
        var bits = Known(caps.mid, caps.pid);
        if (bits is null) return (state, PadInput.Nothing);

        var down = PadButtons.None;
        for (var b = 0; b < Math.Min(32, bits.Length); b++)
            if ((joy.buttons & (1 << b)) != 0) down |= bits[b];

        static double N(int v) => Math.Round(Math.Clamp(v / 65535.0 * 2 - 1, -1, 1), 2);
        // POV is in hundredths of a degree; JOY_POVCENTERED is 0xFFFF. Round to the nearest of 8 compass directions.
        if ((caps.wCaps & 0x10) != 0 && (joy.pov & 0xFFFF) != 0xFFFF)
        {
            var sector = (((joy.pov % 36000) + 36000 + 2250) / 4500) % 8;
            down |= sector switch
            {
                0 => PadButtons.DpadUp,
                1 => PadButtons.DpadUp | PadButtons.DpadRight,
                2 => PadButtons.DpadRight,
                3 => PadButtons.DpadRight | PadButtons.DpadDown,
                4 => PadButtons.DpadDown,
                5 => PadButtons.DpadDown | PadButtons.DpadLeft,
                6 => PadButtons.DpadLeft,
                _ => PadButtons.DpadLeft | PadButtons.DpadUp,
            };
        }

        // WinMM axis slots depend on which axes the device has. With six axes R=Rz, U=Ry, V=Rx.
        // A four-axis pad (X,Y and a right stick) puts the right stick in R=Ry and U=Rx, with no V.
        // A missing axis rests at the centre, never at 0 (which would look like full deflection).
        var hasR = (caps.wCaps & 0x2) != 0;
        var hasU = (caps.wCaps & 0x4) != 0;
        var hasV = (caps.wCaps & 0x8) != 0;
        var rx = hasV ? joy.v : hasU ? joy.u : Center;
        var ry = hasV ? joy.u : hasR ? joy.r : Center;
        var l2 = down.HasFlag(PadButtons.LeftTrigger) ? (byte)255 : (byte)0;
        var r2 = down.HasFlag(PadButtons.RightTrigger) ? (byte)255 : (byte)0;
        return (state with { Readable = true }, new PadInput(down, N(joy.x), -N(joy.y), N(rx), -N(ry), l2, r2));
    }
}
