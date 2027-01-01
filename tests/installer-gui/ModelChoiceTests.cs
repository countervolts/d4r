namespace D4RInstaller.Tests;

public sealed class ModelChoiceTests
{
    private static readonly string[] All = ["rr-f", "k", "m"];

    [Fact]
    public void Single_models_only_with_a_script_that_can_build_them()
    {
        var can = InstallScriptCapabilities.Empty with { SupportsModels = true, SupportsNoEngine = true };
        var allOrNone = InstallScriptCapabilities.Empty with { SupportsNoEngine = true };
        Assert.Equal(["k"], InstallPlan.ModelsBuilt(can, ["k"], All));
        Assert.Equal(All, InstallPlan.ModelsBuilt(allOrNone, ["k"], All));
        Assert.Equal(All, InstallPlan.ModelsBuilt(null, ["k"], All));   // not downloaded yet
        Assert.Empty(InstallPlan.ModelsBuilt(allOrNone, [], All));      // -NoEngine
        Assert.Equal(All, InstallPlan.ModelsBuilt(InstallScriptCapabilities.Empty, [], All));
    }

    [Fact]
    public void The_repositorys_script_is_understood()
    {
        var caps = InstallEnvironment.ReadScriptCapabilities(ConsentTests.RepoScript());
        Assert.True(caps is { SupportsYes: true, SupportsNoEngine: true, SupportsUniversal: true });
    }

    [Fact]
    public void FramePacing_is_known()
    {
        using var dir = new TempDir();
        string script = dir.Write("install.ps1", "param([switch]$Yes, [ValidateSet('normal', 'driver')]\n[string]$FramePacing, [switch]$BrandNew)");
        Assert.Equal(["BrandNew"], InstallEnvironment.ReadScriptCapabilities(script).UnknownParameters);
    }
}
