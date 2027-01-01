namespace D4RInstaller.Tests;

public sealed class ProxyTests
{
    [Fact]
    public void The_system_proxy_is_used_without_a_proxy_variable()
    {
        foreach (string name in new[] { "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY" }) Environment.SetEnvironmentVariable(name, null);
        using var handler = ReleaseChecker.CreateHandler(4);
        Assert.True(handler.UseProxy);
        Assert.Null(handler.Proxy);   // HttpClient.DefaultProxy: the variables, else Windows' own settings
    }
}
