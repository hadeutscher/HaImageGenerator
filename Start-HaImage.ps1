param(
    [string]$Config,
    [string]$BindAddress = "127.0.0.1",
    [int]$Port = 8765,
    [string[]]$AllowHost = @()
)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    $launcher = Join-Path $PSScriptRoot "haimage.exe"
    if (-not (Test-Path -LiteralPath $launcher -PathType Leaf)) {
        $launcher = "haimage.exe"
    }
    $serverArgs = @("--host", $BindAddress, "--port", $Port)
    if ($Config) {
        $serverArgs += @("--config", $Config)
    }
    foreach ($name in $AllowHost) {
        $serverArgs += @("--allow-host", $name)
    }
    & $launcher @serverArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
