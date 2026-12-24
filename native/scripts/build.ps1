# Standalone Windows build. Requires only Zig on PATH or -Zig path/to/zig.exe.
param([string]$Zig = 'zig')
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$Out = Join-Path $Root 'build'
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Compiler = (Get-Command $Zig -CommandType Application).Source
Push-Location $Out
try {
    $Objects = @()
    foreach ($Unit in @("simulator/api", "inference/prepare", "inference/sampler", "inference/sparse")) {
        $Object = ($Unit -replace '/', '_') + ".obj"
        & $Compiler c++ -std=c++17 -O1 -g0 -DNDEBUG -c "$PSScriptRoot/../$Unit.cpp" -o $Object
        if ($LASTEXITCODE) { throw "Failed to compile $Unit" }
        $Objects += $Object
    }
    & $Compiler c++ -shared @Objects -o wb_sim.dll
    if ($LASTEXITCODE) { throw 'Failed to link library' }
    & $Compiler c++ -std=c++17 -O1 -g0 -DNDEBUG "$PSScriptRoot/../simulator/main.cpp" @Objects -o wb_sim.exe
    if ($LASTEXITCODE) { throw 'Failed to link CLI' }
} finally {
    Pop-Location
}
