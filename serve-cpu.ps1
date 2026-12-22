$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
& .\.venv\Scripts\python.exe -B -m flask --app app run --host 127.0.0.1 --port 5052
exit $LASTEXITCODE
