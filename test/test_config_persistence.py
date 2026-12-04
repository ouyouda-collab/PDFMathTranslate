import json
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pdf2zh.config import ConfigManager


class Translator:
    name = "openai"
    envs = {"OPENAI_API_KEY": None, "OPENAI_MODEL": "default", "OPTION": ""}


class TestConfigPersistence(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.home = patch.object(Path, "home", return_value=Path(self.directory.name))
        self.home.start()
        self.addCleanup(self.home.stop)
        self.previous = ConfigManager._instance
        ConfigManager._instance = None
        self.addCleanup(setattr, ConfigManager, "_instance", self.previous)

    def test_edits_survive_restart_and_preserve_other_fields(self):
        ConfigManager.set_translator_env(Translator, "OPENAI_API_KEY", "test-key")
        ConfigManager.set_translator_env(Translator, "OPENAI_MODEL", "custom-model")
        ConfigManager.set("PDF2ZH_SERVICE", "OpenAI")
        path = ConfigManager.get_instance()._config_path
        ConfigManager._instance = None
        self.assertEqual(ConfigManager.get("PDF2ZH_SERVICE"), "OpenAI")
        self.assertEqual(ConfigManager.get_translator_by_name("openai"), {
            "OPENAI_API_KEY": "test-key", "OPENAI_MODEL": "custom-model", "OPTION": "",
        })
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_repeated_values_and_shared_containers_survive_save(self):
        shared = {"empty": "", "enabled": True, "limit": -1}
        ConfigManager.set("services", [shared, shared])
        ConfigManager._instance = None
        self.assertEqual(ConfigManager.get("services"), [shared, shared])

    def test_only_actual_cycles_are_removed(self):
        cyclic = {"value": ""}
        cyclic["self"] = cyclic
        ConfigManager.set("cycle", cyclic)
        ConfigManager._instance = None
        self.assertEqual(ConfigManager.get("cycle"), {"value": "", "self": None})

    def test_explicit_empty_and_missing_new_fields(self):
        ConfigManager.set_translator_by_name("openai", {"OPTION": ""})
        self.assertEqual(ConfigManager.get_env_by_translatername(Translator, "OPTION", "fallback"), "")
        self.assertEqual(ConfigManager.get_env_by_translatername(Translator, "NEW", "fallback"), "fallback")

    def test_failed_write_keeps_previous_config(self):
        ConfigManager.set("value", "old")
        path = ConfigManager.get_instance()._config_path
        with patch("pdf2zh.config.os.replace", side_effect=OSError("test failure")):
            with self.assertRaises(OSError):
                ConfigManager.set("value", "new")
        self.assertEqual(json.loads(path.read_text())["value"], "old")
        self.assertEqual(list(path.parent.glob(".config-*")), [])

    def test_gui_saves_without_constructing_translator(self):
        from pdf2zh import gui
        with patch.object(gui, "flag_demo", False):
            gui.save_service_setting("OpenAI", 1, "test-key")
            gui.save_service_setting("OpenAI", 2, "test-model")
            gui.save_service_setting("OpenAI", 1, "***")
            gui.save_service_setting("Bing", 8, "ignored")
        ConfigManager._instance = None
        saved = ConfigManager.get_translator_by_name("openai")
        self.assertEqual(saved["OPENAI_API_KEY"], "test-key")
        self.assertEqual(saved["OPENAI_MODEL"], "test-model")

    def test_demo_does_not_save_visitors_credentials(self):
        from pdf2zh import gui
        with patch.object(gui, "flag_demo", True):
            gui.save_service_setting("OpenAI", 1, "test-key")
        self.assertIsNone(ConfigManager.get_translator_by_name("openai"))

    def test_gui_registers_user_input_autosave_for_every_service_field(self):
        from pdf2zh import gui
        fields = gui.envs[:gui.env_field_count]
        for index, field in enumerate(fields):
            callbacks = [
                callback for callback in gui.demo.fns.values()
                if callback.inputs == [gui.service, field]
                and (field._id, "input") in callback.targets
            ]
            self.assertEqual(len(callbacks), 1)
            with patch.object(gui, "save_service_setting") as save:
                callbacks[0].fn("OpenAI", "test-value")
            save.assert_called_once_with("OpenAI", index, "test-value")
