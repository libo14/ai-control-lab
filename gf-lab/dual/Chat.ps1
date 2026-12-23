$ErrorActionPreference = "Stop"
$path = (wsl.exe -d Ubuntu -- wslpath -a ($PSScriptRoot.Replace('\','/'))).Trim()
if ($MyInvocation.ExpectingInput) {
  $input | wsl.exe -d Ubuntu -- bash "$path/start.sh" --chat
} else {
  wsl.exe -d Ubuntu -- bash "$path/start.sh" --chat
}
if ($LASTEXITCODE -ne 0) { throw "dsh exited with $LASTEXITCODE" }
