namespace D4RInstaller.Tests;

public sealed class ReleaseCheckerTests : IDisposable
{
    private const string Official = "https://example.test/official/d4r-windows.zip";
    private const string Fork = "https://example.test/fork/d4r-windows.zip";

    private readonly TempDir _dir = new();
    private readonly FakeWeb _web = new();
    private readonly HttpClient _http = ReleaseChecker.Http, _downloadHttp = ReleaseChecker.DownloadHttp;

    public ReleaseCheckerTests()
    {
        ReleaseChecker.Http = new HttpClient(_web) { Timeout = TimeSpan.FromSeconds(0.3) };
        ReleaseChecker.DownloadHttp = new HttpClient(_web);
        _web.Files[Official] = FakeWeb.Zip(("install.ps1", "# official"), ("d4r/last.txt", "official"));
        _web.Files[Fork] = FakeWeb.Zip(("install.ps1", "# fork"), ("d4r/last.txt", "fork"));
        _web.Files[Official + ".sha256"] = FakeWeb.Text(FakeWeb.Sha256(_web.Files[Official]) + "  d4r-windows.zip");
    }

    public void Dispose()
    {
        (ReleaseChecker.Http, ReleaseChecker.DownloadHttp) = (_http, _downloadHttp);
        _dir.Dispose();
    }

    private ReleaseInfo Release(ReleaseChannel channel, string url, bool checksum = false) =>
        new(channel, ReleaseKind.GitHubAsset, "v0.2.1", "t", DateTimeOffset.Now, "", "d4r-windows.zip", url,
            _web.Files[url].Length, checksum ? url + ".sha256" : null);

    private string WorkDir(ReleaseInfo release) => ReleaseChecker.GetWorkDir(_dir["releases"], release);

    private async Task<string> Install(ReleaseInfo release, string? workDir = null, CancellationToken ct = default)
    {
        string root = await ReleaseChecker.DownloadAndExtractAsync(release, workDir ?? WorkDir(release), null, (_, _) => { }, ct);
        return File.ReadAllText(Path.Combine(root, "install.ps1"));
    }

    [Fact]
    public async Task A_fork_with_the_same_tag_and_file_name_never_replaces_the_official_package()
    {
        var official = Release(ReleaseChannel.Stable, Official, checksum: true);
        var fork = Release(ReleaseChannel.Custom, Fork);
        Assert.NotEqual(WorkDir(official), WorkDir(fork));
        Assert.Equal("# official", await Install(official));
        Assert.Equal("# fork", await Install(fork));
        Assert.Equal("# official", await Install(official));
    }

    [Fact]
    public async Task An_extracted_package_is_reused_only_for_the_archive_it_came_from()
    {
        var official = Release(ReleaseChannel.Stable, Official, checksum: true);
        await Install(official, _dir["one"]);
        await Install(Release(ReleaseChannel.Custom, Fork), _dir["two"]);
        Directory.Delete(_dir[@"one\pkg"], true);
        Directory.Move(_dir[@"two\pkg"], _dir[@"one\pkg"]);
        File.Copy(_dir[@"two\pkg.sha256"], _dir[@"one\pkg.sha256"], true);
        Assert.Equal("# official", await Install(official, _dir["one"]));
    }

    [Fact]
    public async Task A_partly_extracted_package_is_extracted_again()
    {
        var official = Release(ReleaseChannel.Stable, Official, checksum: true);
        string work = WorkDir(official);
        Directory.CreateDirectory(Path.Combine(work, "pkg"));
        File.WriteAllBytes(Path.Combine(work, "d4r-windows.zip"), _web.Files[Official]);
        File.WriteAllText(Path.Combine(work, "pkg", "install.ps1"), "# official");
        await Install(official);
        Assert.True(File.Exists(Path.Combine(work, "pkg", "d4r", "last.txt")));
    }

    [Fact]
    public async Task A_complete_package_is_reused()
    {
        var official = Release(ReleaseChannel.Stable, Official, checksum: true);
        await Install(official);
        string script = Path.Combine(WorkDir(official), "pkg", "install.ps1");
        File.WriteAllText(script, "# edited by the user");
        Assert.Equal("# edited by the user", await Install(official));
    }

    [Fact]
    public async Task A_wrong_checksum_is_refused()
    {
        _web.Files[Official + ".sha256"] = FakeWeb.Text(new string('0', 64));
        await Assert.ThrowsAsync<InvalidDataException>(() => Install(Release(ReleaseChannel.Stable, Official, checksum: true)));
    }

    [Fact]
    public void The_installed_marker_keeps_the_source()
    {
        var official = Release(ReleaseChannel.Stable, Official);
        var fork = Release(ReleaseChannel.Custom, Fork);
        ReleaseChecker.SaveLocalVersion(_dir.Path, fork);
        var parts = File.ReadAllText(_dir[".d4r-version"]).Split('|');
        var local = new LocalVersionInfo(parts[1], parts[0], parts[2], parts[3]);
        Assert.True(ReleaseChecker.IsInstalled(fork, local));
        Assert.False(ReleaseChecker.IsInstalled(official, local));
        Assert.True(ReleaseChecker.IsInstalled(official, new LocalVersionInfo("0.2.1", "stable", null)));   // a VERSION file
    }

    [Fact]
    public async Task A_checksum_server_that_never_answers_is_a_network_failure_not_a_cancel()
    {
        _web.NeverAnswers.Add(Official + ".sha256");
        await Assert.ThrowsAsync<TimeoutException>(() => Install(Release(ReleaseChannel.Stable, Official, checksum: true)));
    }

    [Fact]
    public async Task A_release_list_that_never_answers_is_a_network_failure_not_a_cancel()
    {
        _web.NeverAnswers.Add("https://api.github.com/repos/countervolts/d4r/releases?per_page=30");
        await Assert.ThrowsAsync<TimeoutException>(() => ReleaseChecker.FetchWindowsReleasesAsync(ReleaseChannel.Stable));
    }

    [Fact]
    public async Task The_users_cancel_stays_a_cancel()
    {
        _web.NeverAnswers.Add(Official);
        using var cancel = new CancellationTokenSource(50);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Install(Release(ReleaseChannel.Stable, Official), ct: cancel.Token));
    }

    [Fact]
    public async Task An_expired_token_variable_does_not_block_a_public_repository()
    {
        const string list = "https://api.github.com/repos/countervolts/d4r/releases?per_page=30";
        _web.Files[list] = FakeWeb.Text($$"""
            [{"tag_name":"v0.2.1","assets":[{"name":"d4r-windows.zip","browser_download_url":"{{Official}}","url":"https://api.github.com/a/1","size":5}]}]
            """);
        _web.Refuse = request => request.Headers.Authorization == null ? null : System.Net.HttpStatusCode.Unauthorized;
        string? before = Environment.GetEnvironmentVariable("GH_TOKEN");
        Environment.SetEnvironmentVariable("GH_TOKEN", "expired");
        try
        {
            var release = Assert.Single(await ReleaseChecker.FetchWindowsReleasesAsync(ReleaseChannel.Stable));
            Assert.False(release.IsPrivateAuth);
            Assert.Equal(new[] { "expired", null }, _web.Requests.Select(r => r.Token));
        }
        finally { Environment.SetEnvironmentVariable("GH_TOKEN", before); }
    }

    [Fact]
    public void Copying_a_package_stops_when_cancelled()
    {
        for (int i = 0; i < 200; i++) _dir.Write($@"from\{i}.txt", "x");
        Directory.CreateDirectory(_dir["to"]);
        using var cancel = new CancellationTokenSource();
        using var watch = new FileSystemWatcher(_dir["to"]) { EnableRaisingEvents = true };
        watch.Created += (_, _) => cancel.Cancel();
        cancel.CancelAfter(TimeSpan.FromSeconds(5));
        Action copy = () => { for (int i = 0; i < 50; i++) ReleaseChecker.CopyDirectoryContents(_dir["from"], _dir["to"], cancel.Token); };
        Assert.Throws<OperationCanceledException>(copy);
    }

    [Fact]
    public void A_download_without_a_checksum_is_marked_as_not_verified()
    {
        Assert.False(Release(ReleaseChannel.Stable, Official, checksum: true).IsUnverifiable);
        Assert.True(Release(ReleaseChannel.Nightly, Official).IsUnverifiable);
        Assert.False((Release(ReleaseChannel.Custom, Fork) with { Kind = ReleaseKind.LocalZip }).IsUnverifiable);
    }

    [Fact]
    public async Task Custom_fork_branch_shorthand_and_tree_url_resolve_to_archive_zip()
    {
        var fromShorthand = Assert.Single(await ReleaseChecker.ResolveCustomReleasesAsync("LorenzoKy/d4r@feat/test", null));
        Assert.Equal("https://github.com/LorenzoKy/d4r/archive/refs/heads/feat/test.zip", fromShorthand.DownloadUrl);
        Assert.Equal(ReleaseKind.DirectUrl, fromShorthand.Kind);

        var fromUrl = Assert.Single(await ReleaseChecker.ResolveCustomReleasesAsync("https://github.com/SousaTrashBin/d4r/tree/main", null));
        Assert.Equal("https://github.com/SousaTrashBin/d4r/archive/refs/heads/main.zip", fromUrl.DownloadUrl);

        var fromEncoded = Assert.Single(await ReleaseChecker.ResolveCustomReleasesAsync("https://github.com/owner/repo/tree/feat/my%20branch", null));
        Assert.Equal("https://github.com/owner/repo/archive/refs/heads/feat/my%20branch.zip", fromEncoded.DownloadUrl);
    }
}
