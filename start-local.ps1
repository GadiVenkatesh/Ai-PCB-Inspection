$ErrorActionPreference = "Stop"

Write-Host "AI PCB Inspection - local Docker launcher" -ForegroundColor Cyan

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "Docker CLI not found. Install and start Docker Desktop, then run this script again."
}

$weights = Join-Path $PSScriptRoot "backend/weights/best.pt"
if (-not (Test-Path $weights)) {
    throw "Model file missing: $weights. Extract the integration ZIP into the repository root first."
}

Push-Location $PSScriptRoot
try {
    docker info *> $null
    if ($LASTEXITCODE -ne 0) {
        throw "Docker Desktop is installed but not running. Start Docker Desktop and retry."
    }

    Write-Host "Building image (CPU inference)..." -ForegroundColor Yellow
    docker build -t ai-pcb-inspection .
    if ($LASTEXITCODE -ne 0) { throw "Docker build failed. Review the build output above." }

    $existing = docker ps -aq --filter "name=^ai-pcb-inspection$"
    if ($existing) {
        docker rm -f ai-pcb-inspection | Out-Null
    }

    Write-Host "Starting container..." -ForegroundColor Yellow
    docker run -d --name ai-pcb-inspection -p 7860:7860 ai-pcb-inspection
    if ($LASTEXITCODE -ne 0) { throw "Container failed to start. Check whether port 7860 is already in use." }

    $health = $null
    for ($i = 0; $i -lt 45; $i++) {
        Start-Sleep -Seconds 2
        try {
            $health = Invoke-RestMethod -Uri "http://localhost:7860/api/health" -TimeoutSec 3
            break
        } catch {
            # The app may still be starting or loading the model.
        }
    }

    if (-not $health) {
        docker logs ai-pcb-inspection
        throw "API did not become ready. Container logs are shown above."
    }

    $health | Format-List
    if (-not $health.model_ready) {
        docker logs ai-pcb-inspection
        throw "API is up, but model_ready is false. See model_message and container logs."
    }

    Write-Host "SUCCESS: model is loaded." -ForegroundColor Green
    Write-Host "Open http://localhost:7860/ to use the inspection UI."
    Write-Host "API docs: http://localhost:7860/docs"
} finally {
    Pop-Location
}
