from review_insight.config import reload_settings


def test_no_key_falls_back_to_demo(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "")
    settings = reload_settings()
    assert settings.demo_mode is True


def test_demo_flag_overrides_key(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-placeholder-not-real")
    settings = reload_settings()
    assert settings.demo_mode is True
    assert "演示模式" in settings.mode_label
