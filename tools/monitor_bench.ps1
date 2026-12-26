# Optional sidecar. Run in another PowerShell window alongside the benchmark.
[CmdletBinding()]
param(
    [ValidateRange(1, 86400)][int]$Samples = 300,
    [ValidateRange(0, 128)][int]$Gpu = 0
)

$ErrorActionPreference = 'Stop'
$smi = (Get-Command nvidia-smi.exe -CommandType Application).Source
$reads = $null
try {
    try {
        # System-wide disk reads to resolve hard faults, including mapped files.
        $reads = [System.Diagnostics.PerformanceCounter]::new('Memory', 'Page Reads/sec')
        $null = $reads.NextValue()
    } catch {
        if ($reads) { $reads.Dispose() }
        $reads = $null
        Write-Warning 'Windows paging counter unavailable. The page reads column will be blank.'
    }
    for ($i = 0; $i -lt $Samples; $i++) {
        Start-Sleep -Seconds 1
        $fields = & $smi -i $Gpu --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.free --format=csv,noheader,nounits
        if ($LASTEXITCODE -ne 0) { throw 'GPU telemetry query failed' }
        $values = $fields -split ',\s*'
        [pscustomobject]@{
            UTC = [DateTime]::UtcNow.ToString('o')
            GpuIndex = $Gpu
            SmMHz = $values[0]
            MemoryMHz = $values[1]
            Watts = $values[2]
            TemperatureC = $values[3]
            FreeMiB = $values[4]
            SystemPageReadsPerSec = if ($reads) { $reads.NextValue() }
        }
    }
} finally {
    if ($reads) { $reads.Dispose() }
}
