namespace D4RInstaller.Tests;

public sealed class ProgressTests
{
    [Fact]
    public void Real_rx9060xt_two_batch_compile_stays_proportional_and_monotonic()
    {
        var tracker = new StageTranslator.CompileProgressTracker();
        tracker.Reset(expectedRr: 3, expectedSr: 6);

        double? Step(string line) => tracker.Parse(line)?.ProgressFloor;

        Assert.NotNull(Step("NVIDIA DLLs are already installed and verified."));
        Assert.NotNull(Step("Building the Ray Reconstruction models (rr-d, rr-e, rr-f) from nvngx_dlssd.dll..."));
        double rrStart = Step("  [------------------------] 0/3  rr-f: compiling  30s")!.Value;
        double rrMid = Step("  [################--------] 2/3  rr-e: compiling  2m 30s")!.Value;
        Assert.True(rrStart < 30, $"Expected RR start < 30%, got {rrStart:F1}%");
        Assert.True(rrMid < 55, $"Expected RR 2/3 < 55% (not ~90%), got {rrMid:F1}%");

        Step(@"  C:\Users\Test\AppData\Local\d4r\engine-models\abc\rr-f (221 files)");
        Step(@"  C:\Users\Test\AppData\Local\d4r\engine-models\abc\rr-d (118 files)");
        double rrDone = Step(@"  C:\Users\Test\AppData\Local\d4r\engine-models\abc\rr-e (118 files)")!.Value;
        Assert.InRange(rrDone, 44, 52);

        double srStart = Step("Building the Super Resolution models (k, k-ldr, m, m-ldr, l, l-ldr) from what NGX uploaded...")!.Value;
        Step(@"  C:\Users\Test\AppData\Local\d4r\engine-models\abc\k-ldr (188 files)");
        Step(@"  C:\Users\Test\AppData\Local\d4r\engine-models\abc\k (210 files)");
        double mCompile = Step("  [########----------------] 2/6  m: compiling  2m 00s")!.Value;
        Assert.True(srStart >= rrDone - 0.1);
        Assert.InRange(mCompile, 58, 75);

        Step(@"  C:\Users\Test\AppData\Local\d4r\engine-models\abc\m (159 files)");
        Step(@"  C:\Users\Test\AppData\Local\d4r\engine-models\abc\m-ldr (160 files)");
        Step(@"  C:\Users\Test\AppData\Local\d4r\engine-models\abc\l (155 files)");
        double lLdrCompile = Step("  [####################----] 5/6  l-ldr: compiling  5m 01s")!.Value;
        Assert.InRange(lLdrCompile, 84, 94);

        double allModelsDone = Step(@"  C:\Users\Test\AppData\Local\d4r\engine-models\abc\l-ldr (156 files)")!.Value;
        Assert.InRange(allModelsDone, 92, 95);

        double finished = Step("Done.")!.Value;
        Assert.Equal(100, finished);
    }

    [Fact]
    public void Placing_same_model_twice_does_not_double_count()
    {
        var tracker = new StageTranslator.CompileProgressTracker();
        tracker.Reset(expectedRr: 0, expectedSr: 2);
        var first = tracker.Parse(@"  C:\d4r\engine-models\x\k (10 files)");
        var second = tracker.Parse(@"  C:\d4r\engine-models\x\k (10 files)");
        Assert.Equal(1, tracker.CompletedCount);
        Assert.Equal(first!.ProgressFloor, second!.ProgressFloor);
    }

    [Fact]
    public void Done_and_download_phrases_have_no_em_dashes()
    {
        var tracker = new StageTranslator.CompileProgressTracker();
        tracker.Reset(3, 6);
        string[] lines =
        [
            "Downloading nvngx_dlss.dll...",
            "Downloading nvngx_dlssd.dll...",
            "Downloading NVIDIA driver 621.47...",
            "NVIDIA DLLs are already installed and verified.",
            "Done."
        ];
        foreach (string line in lines)
        {
            var upd = tracker.Parse(line);
            Assert.NotNull(upd);
            Assert.DoesNotContain('—', upd!.Message);
        }
    }
}
