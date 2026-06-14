param(
    [string]$Python = "",
    [string]$JavaHome = "C:\Program Files (x86)\Android\openjdk\jdk-17.0.8.101-hotspot",
    [int]$Cores = 16,
    [string]$Mesh = "medium",
    [switch]$Resume,
    [switch]$SkipComsol
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Script = Join-Path $RepoRoot "high_phi_kappa03_single_period_cascade\scripts\run_high_phi_kappa1_spectrum.py"

if ($JavaHome -and (Test-Path $JavaHome)) {
    $env:JAVA_HOME = $JavaHome
    $env:Path = "$JavaHome\bin;$env:Path"
}

if (-not $Python) {
    $Candidate = "E:\CYY\codex\Comsol\.venv\Scripts\python.exe"
    if (Test-Path $Candidate) {
        $Python = $Candidate
    } else {
        $Python = "python"
    }
}

$Args = @($Script, "--cores", "$Cores", "--mesh", $Mesh)
if ($Resume) {
    $Args += "--resume"
}
if ($SkipComsol) {
    $Args += "--skip-comsol"
}

Write-Host "Running high-Phi kappa=1 spectrum and cascade"
Write-Host "Python: $Python"
Write-Host "Script: $Script"
Write-Host "Cores:  $Cores"
Write-Host "Mesh:   $Mesh"
& $Python @Args
