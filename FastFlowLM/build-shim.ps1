<#
.SYNOPSIS
    Builds flmapi.dll from the pinned FastFlowLM checkout and stages a runnable folder.

.DESCRIPTION
    Configures FastFlowLM's own CMake project into build\ with inject.cmake, which adds the flmapi
    target next to flm, builds only that target, and copies it with the engine DLLs, model_list.json,
    model_info.json and the xclbins into run\.
    Needs the tools and C:\dev layout that FastFlowLM\src\WinSetup.ps1 sets up.

.PARAMETER FastFlowLMRoot
    The FastFlowLM checkout to build against, at the commit named in README.md. Defaults to a FastFlowLM
    folder beside this script (ignored by git).
#>
[CmdletBinding()]
param(
    [string]$FastFlowLMRoot,
    [switch]$NoStage
)

$ErrorActionPreference = 'Stop'
$Work = $PSScriptRoot
if (-not $FastFlowLMRoot) { $FastFlowLMRoot = Join-Path $Work 'FastFlowLM' }
$Src = Join-Path $FastFlowLMRoot 'src'
if (-not (Test-Path (Join-Path $Src 'CMakeLists.txt'))) { throw "No FastFlowLM checkout at $FastFlowLMRoot (see README.md)" }
$Build = Join-Path $PSScriptRoot 'build'
$Run = Join-Path $Work 'run'

# x64 developer shell, with the bundled CMake / Ninja and cargo reachable
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'No Visual Studio with the C++ x64 tools found' }
if (-not $env:VSCMD_ARG_TGT_ARCH) {
    Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
}
$env:Path = (Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin') + ';' +
    (Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja') + ';' +
    (Join-Path $env:USERPROFILE '.cargo\bin') + ';' + $env:Path

$ErrorActionPreference = 'Continue'
Push-Location $Src
try {
    cmake --preset windows-ninja -B $Build `
        "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=$((Join-Path $PSScriptRoot 'inject.cmake') -replace '\\', '/')" `
        "-DFLMAPI_DIR=$($PSScriptRoot -replace '\\', '/')" `
        -DFLM_USE_HRX=OFF -DFLM_ENABLE_OGA_HIPEP=OFF -DFLM_BUILD_GEMMA4E=OFF
    if ($LASTEXITCODE -ne 0) { throw "cmake configure failed ($LASTEXITCODE)" }
    cmake --build $Build --target flmapi --parallel
    if ($LASTEXITCODE -ne 0) { throw "cmake build failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
$ErrorActionPreference = 'Stop'

if (-not $NoStage) {
    New-Item -ItemType Directory -Force $Run | Out-Null
    Copy-Item (Join-Path $Src 'lib\xrt\*.dll') $Run -Force
    Copy-Item (Join-Path $Src 'lib\*.dll') $Run -Force
    Copy-Item (Join-Path $Build 'flmapi.dll') $Run -Force
    foreach ($f in @('model_list.json', 'model_info.json')) { Copy-Item (Join-Path $Src $f) $Run -Force }
    $xclbins = Join-Path $Run 'xclbins'
    New-Item -ItemType Directory -Force $xclbins | Out-Null
    Copy-Item (Join-Path $Src 'xclbins\*') $xclbins -Recurse -Force
    Write-Host "Staged in $Run"
}
