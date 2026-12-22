# K04: only terminate a child created here. No PID lookup, shell or inherited console.
function Invoke-VerificationChild([string]$Program, [string[]]$Arguments, [string]$Prefix,
                                  [string]$BinaryHash, [string]$SuiteHash) {
    $limit=130000
    $state=[ordered]@{pid=$null;exit=$null;elapsed_ms=$null;deadline_ms=$limit;timed_out=$false;
        exit_confirmed=$false;kill_requested=$false;streams_closed=$false;outcome='START_FAILED';
        binary=$BinaryHash;suite=$SuiteHash;stdout=$null}
    $info=New-Object Diagnostics.ProcessStartInfo
    $info.FileName=$Program
    $info.Arguments=$Arguments -join ' '
    $info.UseShellExecute=$false
    $info.CreateNoWindow=$true
    $info.RedirectStandardOutput=$true
    $info.RedirectStandardError=$true
    $child=New-Object Diagnostics.Process
    $child.StartInfo=$info
    $started=$false
    $files=@()
    $copies=@()
    $timer=[Diagnostics.Stopwatch]::new()
    try {
        foreach ($ext in 'stdout','stderr') {
            $files+=[IO.File]::Open("$Prefix.$ext",'CreateNew','Write','Read')
        }
        $timer.Start()
        $started=$child.Start()
        if (-not $started) { throw 'Process did not start' }
        $state.pid=$child.Id
        $null=$child.Handle
        $copies+=$child.StandardOutput.BaseStream.CopyToAsync($files[0])
        $copies+=$child.StandardError.BaseStream.CopyToAsync($files[1])
        $left=[int][math]::Max(0,$limit-$timer.ElapsedMilliseconds)
        $done=$child.WaitForExit($left)
        $state.timed_out=(-not $done -or $timer.ElapsedMilliseconds -ge $limit)
        $state.outcome=if ($state.timed_out) {'TIMEOUT'} else {'EXITED'}
    } catch {
        if ($started) { $state.outcome='WATCH_FAILED' }
    } finally {
        if ($started) {
            try {
                if (-not $child.HasExited) {
                    $state.kill_requested=$true
                    try { $child.Kill() } catch { if (-not $child.HasExited) { throw } }
                }
                if ($child.WaitForExit(5000)) {
                    $state.exit=$child.ExitCode
                    $state.exit_confirmed=($null -ne $state.exit)
                }
            } catch { $state.exit_confirmed=$false }
            if (-not $state.exit_confirmed) { $state.outcome='UNCONFIRMED' }
            try {
                if ($copies.Count -eq 2) {
                    $state.streams_closed=[Threading.Tasks.Task]::WaitAll([Threading.Tasks.Task[]]$copies,5000)
                }
            } catch { $state.streams_closed=$false }
        }
        $timer.Stop()
        $state.elapsed_ms=$timer.ElapsedMilliseconds
        if ($state.elapsed_ms -ge $limit -and $state.outcome -eq 'EXITED') {
            $state.timed_out=$true
            $state.outcome='TIMEOUT'
        }
        foreach ($file in $files) { try { $file.Dispose() } catch { $state.streams_closed=$false } }
        $child.Dispose()
        if ($state.streams_closed) {
            try { $state.stdout=(Get-FileHash -LiteralPath "$Prefix.stdout" -Algorithm SHA256).Hash }
            catch { $state.streams_closed=$false }
        }
        if (-not $state.streams_closed -and $state.outcome -eq 'EXITED') { $state.outcome='CAPTURE_FAILED' }
        $bytes=[Text.Encoding]::UTF8.GetBytes(($state | ConvertTo-Json -Compress))
        $file=[IO.File]::Open("$Prefix.json.tmp",'CreateNew','Write','None')
        try { $file.Write($bytes,0,$bytes.Length); $file.Flush($true) } finally { $file.Dispose() }
        [IO.File]::Move("$Prefix.json.tmp","$Prefix.json")
    }
    return $state
}

function Test-ConfirmedExit($Record) {
    return ($Record.exit -is [int] -and $Record.exit -eq 0 -and
        $Record.deadline_ms -is [int] -and $Record.deadline_ms -eq 130000 -and
        ($Record.elapsed_ms -is [int] -or $Record.elapsed_ms -is [long]) -and $Record.elapsed_ms -ge 0 -and $Record.elapsed_ms -lt 130000 -and
        $Record.pid -is [int] -and $Record.pid -gt 0 -and $Record.outcome -ceq 'EXITED' -and
        $Record.exit_confirmed -is [bool] -and $Record.exit_confirmed -and
        $Record.streams_closed -is [bool] -and $Record.streams_closed -and
        $Record.kill_requested -is [bool] -and -not $Record.kill_requested -and
        $Record.timed_out -is [bool] -and -not $Record.timed_out)
}
