"""The production deployment files: `docker-compose.prod.yml`, `deploy/Caddyfile`,
`deploy/prod.env.example` and `scripts/server_setup.sh` (Phase 1, one EC2 server).

Static checks on the committed files, the same style as `tests/test_docker_assets.py`, plus
one behavioural check: that the proxy setting the app runs with makes the rate limiter see a
visitor's real address behind Caddy, and only Caddy's.
"""

import pathlib

import pytest
import yaml
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from app.api.rate_limit import client_identity

ROOT = pathlib.Path(__file__).resolve().parent.parent
LONG_RUNNING = ("db", "app", "caddy")
SECRET_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY")


def _compose() -> dict:
    return yaml.safe_load((ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8"))


def _services() -> dict:
    return _compose()["services"]


def _caddyfile() -> str:
    return (ROOT / "deploy" / "Caddyfile").read_text(encoding="utf-8")


def _caddy_address() -> str:
    return _services()["caddy"]["networks"]["web"]["ipv4_address"]


def _trusted_proxy_setting() -> str:
    command = _services()["app"]["command"]
    assert "--proxy-headers" in command
    return command[command.index("--forwarded-allow-ips") + 1]


# --- the visitor's real address, behind Caddy only ----------------------------


def _identity_app() -> FastAPI:
    app = FastAPI()

    @app.get("/who")
    def who(identity: str = Depends(client_identity)) -> dict:
        return {"identity": identity}

    return app


def _client_from(peer: str) -> TestClient:
    # The same middleware and setting uvicorn applies with
    # `--proxy-headers --forwarded-allow-ips <caddy>`.
    wrapped = ProxyHeadersMiddleware(_identity_app(), trusted_hosts=_trusted_proxy_setting())
    return TestClient(wrapped, client=(peer, 50000))


def test_the_app_trusts_proxy_headers_from_caddys_fixed_address_only() -> None:
    assert _trusted_proxy_setting() == _caddy_address()
    assert _trusted_proxy_setting() != "*"


def test_behind_caddy_each_visitor_is_keyed_by_their_own_address() -> None:
    client = _client_from(_caddy_address())
    first = client.get("/who", headers={"X-Forwarded-For": "203.0.113.7"}).json()
    second = client.get("/who", headers={"X-Forwarded-For": "198.51.100.23"}).json()
    assert first == {"identity": "203.0.113.7"}
    assert second == {"identity": "198.51.100.23"}


def test_a_forged_header_from_anywhere_but_caddy_is_ignored() -> None:
    client = _client_from("192.0.2.50")
    response = client.get("/who", headers={"X-Forwarded-For": "203.0.113.7"}).json()
    assert response == {"identity": "192.0.2.50"}


# --- what the internet can reach ----------------------------------------------


def test_only_caddy_publishes_ports_and_only_80_and_443() -> None:
    published = {name: svc.get("ports") for name, svc in _services().items() if svc.get("ports")}
    assert set(published) == {"caddy"}
    assert sorted(published["caddy"]) == ["443:443", "80:80"]


def test_caddyfile_proxies_to_the_app_and_opens_on_the_demo() -> None:
    source = _caddyfile()
    assert "reverse_proxy app:8000" in source
    assert "redir / /demo" in source
    assert "{$KNOWLEDGEOS_SITE_ADDRESS}" in source
    # No trusted_proxies: Caddy must overwrite, never pass on, a visitor's own X-Forwarded-For.
    config_lines = [line for line in source.splitlines() if not line.strip().startswith("#")]
    assert not any("trusted_proxies" in line for line in config_lines)


# --- how the app runs -------------------------------------------------------


def test_the_app_runs_the_demo_with_the_rate_limit_and_no_model_key() -> None:
    env = _services()["app"]["environment"]
    assert env["KNOWLEDGEOS_DEMO_MODE"] == "true"
    assert env["KNOWLEDGEOS_DEMO_RATE_LIMIT_ENABLED"] == "true"
    assert env["KNOWLEDGEOS_ENVIRONMENT"] == "production"
    assert env["HF_HUB_OFFLINE"] == "1"
    source = (ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8")
    for name in SECRET_NAMES:
        assert name not in source


def test_the_app_runs_one_process() -> None:
    # Each worker would load both models again, and the limiter's counts are per process.
    assert "--workers" not in _services()["app"]["command"]


def test_the_database_password_is_required_never_defaulted() -> None:
    env = _services()["db"]["environment"]
    assert env["POSTGRES_PASSWORD"].startswith("${POSTGRES_PASSWORD:?")
    assert "${POSTGRES_PASSWORD:?" in _services()["app"]["environment"]["KNOWLEDGEOS_DATABASE_URL"]


def test_migrations_are_a_separate_step_the_app_waits_for() -> None:
    services = _services()
    assert services["migrate"]["command"] == ["alembic", "upgrade", "head"]
    assert services["app"]["depends_on"]["migrate"]["condition"] == "service_completed_successfully"
    assert services["caddy"]["depends_on"]["app"]["condition"] == "service_healthy"


def test_models_come_from_a_volume_the_app_mounts_read_only() -> None:
    services = _services()
    assert "models:/home/knowledgeos/.cache/huggingface:ro" in services["app"]["volumes"]
    assert services["models"]["profiles"] == ["setup"]  # never started by `up`
    assert services["models"]["command"] == ["python", "scripts/download_models.py"]


def test_long_running_services_restart_on_their_own() -> None:
    for name in LONG_RUNNING:
        assert _services()[name]["restart"] == "unless-stopped", name


@pytest.mark.parametrize("name", ["db", "migrate", "models", "app", "caddy"])
def test_every_service_has_capped_logs(name: str) -> None:
    logging = _services()[name]["logging"]
    assert logging["driver"] == "json-file"
    assert logging["options"]["max-size"] == "10m"
    assert logging["options"]["max-file"] == "3"


def test_the_prod_project_name_differs_from_local_development() -> None:
    # Rehearsing on a laptop must never reuse the local stack's volumes.
    assert _compose()["name"] == "knowledgeos-prod"


# --- settings and server setup ----------------------------------------------


def test_the_env_example_names_both_settings_with_no_value() -> None:
    lines = (ROOT / "deploy" / "prod.env.example").read_text(encoding="utf-8").splitlines()
    settings = dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))
    assert settings == {"KNOWLEDGEOS_SITE_ADDRESS": "", "POSTGRES_PASSWORD": ""}


def test_the_dockerfile_prepares_the_model_cache_for_the_app_user() -> None:
    source = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "/home/knowledgeos/.cache/huggingface" in source


def _setup_script() -> str:
    return (ROOT / "scripts" / "server_setup.sh").read_text(encoding="utf-8")


def test_server_setup_stops_on_the_first_error() -> None:
    assert "set -euo pipefail" in _setup_script()


def test_server_setup_turns_on_automatic_security_updates() -> None:
    source = _setup_script()
    assert "apt-get install -y unattended-upgrades" in source
    assert 'APT::Periodic::Unattended-Upgrade "1";' in source
    assert 'Unattended-Upgrade::Automatic-Reboot "true";' in source
    assert "systemctl enable --now unattended-upgrades" in source


def test_server_setup_caps_docker_and_journal_logs() -> None:
    source = _setup_script()
    assert '"max-size": "10m"' in source and '"max-file": "3"' in source
    assert "SystemMaxUse=200M" in source


def test_server_setup_adds_swap_and_installs_compose_from_dockers_repository() -> None:
    source = _setup_script()
    assert "SWAP_SIZE=2G" in source
    assert "https://download.docker.com/linux/ubuntu" in source
    assert "docker-compose-plugin" in source
    # Never pipes a downloaded script straight into a shell.
    assert "| sh" not in source and "| bash" not in source


def test_ci_builds_and_runs_the_image_on_arm64_too() -> None:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    build = workflow["jobs"]["docker-build"]
    assert "ubuntu-24.04-arm" in build["strategy"]["matrix"]["runner"]
    steps = " ".join(step.get("run", "") for step in build["steps"])
    assert "docker-compose.prod.yml config -q" in steps
    assert "caddy validate" in steps
    assert "shellcheck scripts/server_setup.sh" in steps


def test_the_app_gets_a_long_start_up_allowance_before_it_counts_as_unhealthy() -> None:
    """Caddy waits for the app to be healthy. In the local rehearsal of 2026-12-10 the app took
    2 minutes to start (it stores the demo documents and loads a model first); with the image's
    10-second allowance it was marked unhealthy and Caddy never started."""
    check = _services()["app"]["healthcheck"]
    assert "/health" in " ".join(check["test"])
    assert check["start_period"] == "300s"
    assert check["start_interval"] == "5s"


@pytest.mark.parametrize("name", ["migrate", "models"])
def test_one_off_jobs_do_not_run_the_web_health_check(name: str) -> None:
    # Otherwise `docker ps` reports a perfectly normal model download as "unhealthy".
    assert _services()[name]["healthcheck"] == {"disable": True}


def test_the_database_gets_a_start_up_allowance_for_its_first_creation() -> None:
    check = _services()["db"]["healthcheck"]
    assert check["start_period"] == "120s"


def test_ci_runs_the_torch_smoke_check_inside_the_image() -> None:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    steps = " ".join(step.get("run", "") for step in workflow["jobs"]["docker-build"]["steps"])
    assert "scripts/torch_smoke.py" in steps
    source = (ROOT / "scripts" / "torch_smoke.py").read_text(encoding="utf-8")
    assert "from_pretrained" not in source  # never downloads weights (D9)


def test_every_database_image_is_the_same_exact_pgvector_version() -> None:
    """A floating tag such as `pg16` moves: on 2026-12-11 CI got pgvector 1.0.0 while a laptop's
    copy of the same tag had 0.8.7. Pinned to one exact version everywhere, so local development,
    the demo, CI and the server all run the same database."""
    import re

    images = {
        name: yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))["services"]["db"]["image"]
        for name in ("docker-compose.yml", "docker-compose.demo.yml", "docker-compose.prod.yml")
    }
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    images["ci.yml"] = ci["jobs"]["test"]["services"]["postgres"]["image"]
    for where, image in images.items():
        assert re.fullmatch(r"pgvector/pgvector:\d+\.\d+\.\d+-pg16", image), (where, image)
    assert len(set(images.values())) == 1, images
