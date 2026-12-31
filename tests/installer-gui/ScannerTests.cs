namespace D4RInstaller.Tests;

public sealed class ScannerTests
{
    [Fact]
    public void A_scan_cut_short_says_so()
    {
        var inTime = new OptiScalerScanner.ScanClock(TimeSpan.FromHours(1));
        Assert.False(inTime.IsOver());
        Assert.False(inTime.CutShort);
        var late = new OptiScalerScanner.ScanClock(TimeSpan.FromTicks(-1));
        Assert.False(late.CutShort);   // finished before anybody asked: the list is complete
        Assert.True(late.IsOver());
        Assert.True(late.CutShort);
    }
}
