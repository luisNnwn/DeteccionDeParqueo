import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import call, Mock, patch

import numpy as np

import app
import parking_engine as engine


class LocalAnalyzeTests(unittest.TestCase):
    def test_load_settings_removes_retired_remote_ai_options(self):
        legacy_settings = {
            "ollama_url": "http://localhost:11434",
            "model": "gemma4:31b-cloud",
            "api_key": "old-key",
            "fallback_opencv": True,
            "motor": "local",
            "settings_version": engine.SETTINGS_VERSION,
        }

        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "settings.json"
            path.write_text(json.dumps(legacy_settings), encoding="utf-8")
            with patch.object(engine, "SETTINGS_PATH", path):
                settings = engine.load_settings()

            saved_settings = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(settings["yolo_model"], engine.DEFAULT_SETTINGS["yolo_model"])
        self.assertNotIn("ollama_url", settings)
        self.assertNotIn("ollama_url", saved_settings)
        self.assertNotIn("model", saved_settings)
        self.assertNotIn("api_key", saved_settings)
        self.assertNotIn("fallback_opencv", saved_settings)

    def test_last_state_roundtrip_requires_same_space_configuration(self):
        app_instance = app.App.__new__(app.App)
        app_instance.config = {
            "reference_path": "reference.jpg",
            "reference_width": 100,
            "reference_height": 100,
            "spaces": [
                {"id": "A1", "points": [[10, 10], [90, 10], [90, 90], [10, 90]]},
                {"id": "A2", "points": [[110, 10], [190, 10], [190, 90], [110, 90]]},
            ],
        }
        result = {
            "timestamp": "18/11/2026 11:13:06",
            "occupied": {
                "A1": {"type": "auto", "color": "azul"},
                "A2": None,
            },
        }

        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "last_state.json"
            with patch.object(app, "LAST_STATE_PATH", path):
                app_instance._save_last_state(result)
                restored = app_instance._load_last_state()
                self.assertEqual(restored["occupied"], result["occupied"])
                self.assertEqual(restored["timestamp"], result["timestamp"])

                map_widget = Mock()
                map_widget.winfo_width.return_value = 600
                map_widget.winfo_height.return_value = 300
                app_instance.map = map_widget
                app_instance.last_result = restored
                app.App.refresh_map(app_instance)
                labels = [
                    item.kwargs.get("text")
                    for item in map_widget.create_text.call_args_list
                ]
                self.assertIn("OCUPADO", labels)
                self.assertIn("LIBRE", labels)

                app_instance.config["spaces"][0]["points"][0][0] = 11
                self.assertIsNone(app_instance._load_last_state())
                map_widget.reset_mock()
                app.App.refresh_map(app_instance)
                labels = [
                    item.kwargs.get("text")
                    for item in map_widget.create_text.call_args_list
                ]
                self.assertIn("SIN ANALISIS", labels)
                self.assertNotIn("LIBRE", labels)

    def test_map_mousewheel_scrolls_up_and_down(self):
        map_widget = Mock()
        app_instance = SimpleNamespace(map=map_widget)

        self.assertEqual(
            app.App._scroll_map(app_instance, SimpleNamespace(delta=120)), "break"
        )
        self.assertEqual(
            app.App._scroll_map(app_instance, SimpleNamespace(delta=-120)), "break"
        )
        self.assertEqual(
            app.App._scroll_map(app_instance, SimpleNamespace(delta=30)), "break"
        )

        self.assertEqual(
            map_widget.yview_scroll.call_args_list,
            [call(-1, "units"), call(1, "units"), call(-1, "units")],
        )

    def test_yolo_hit_marks_space_occupied_over_clean_asphalt(self):
        space_id = "A1"
        spaces = [
            {
                "id": space_id,
                "points": [(10, 10), (90, 10), (90, 90), (10, 90)],
            }
        ]
        config = {"reference_width": 100, "reference_height": 100}
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        vehicle = {
            "poly": np.array([[20, 20], [70, 20], [70, 70], [20, 70]]),
            "box": (20, 20, 70, 70),
            "type": "auto",
            "conf": 0.3,
        }
        features = {
            space_id: {
                "std": 0.0,
                "edge": 0.0,
                "mean": 100.0,
                "tile": np.zeros((4, 4), dtype=np.float32),
                "hsv": (0, 0, 100),
            }
        }

        with patch.object(engine.BASELINE, "sync"), \
             patch.object(engine.BASELINE, "data", {}), \
             patch("parking_engine._compute_features", return_value=features), \
             patch("parking_engine._asphalt_dev", return_value={space_id: 0.0}), \
             patch("parking_engine.detect_vehicles", return_value=[vehicle]), \
             patch("parking_engine._drop_shadows", return_value=[vehicle]):
            result, mode = engine.local_analyze(frame, spaces, config)

        self.assertEqual(mode, "yolo")
        self.assertTrue(result[space_id]["occupied"])


if __name__ == "__main__":
    unittest.main()
