import unittest

from slowmo import run_marks, video_of


class SlowmoTests(unittest.TestCase):
    def test_marks_are_shifted_into_video_time_and_labelled(self) -> None:
        meta = {
            "events": [
                {"t": 0.0, "event": "video 2.500 C:/logs/videos/run.webm"},
                {"t": 1.2, "event": "single post-strip vault"},
            ],
            "inputs": {
                "commands": [{"key": "Space", "start": 1.0, "end": 1.05, "completed": True}],
                "events": [
                    {"t": 1.01, "key": "Space", "type": "keydown", "repeat": False, "source": "automation-window"},
                    {"t": 1.5, "key": "ArrowUp", "type": "keydown", "repeat": False, "source": "manual-candidate"},
                    {"t": 1.6, "key": "ArrowUp", "type": "keyup", "repeat": False, "source": "manual-candidate"},
                ],
            },
        }

        video, offset = video_of(meta)
        marks = run_marks(meta, offset)

        self.assertEqual(str(video).replace("\\", "/"), "C:/logs/videos/run.webm")
        self.assertEqual(offset, 2.5)
        self.assertEqual(
            [(mark["t"], mark["label"]) for mark in marks],
            [(3.5, "auto JUMP"), (3.7, "single post-strip vault"), (4.0, "you UP")],
        )

    def test_run_without_video_has_no_video(self) -> None:
        self.assertIsNone(video_of({"events": [{"t": 0.1, "event": "single post-strip vault"}]}))


if __name__ == "__main__":
    unittest.main()
