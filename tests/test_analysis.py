import sys
from contextlib import chdir
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd
import soundfile as sf
from notebook_code import load_cells

study = load_cells(
    "02_birdnet_study.ipynb",
    "working-directory",
    "fn-notebook-directory",
    "analysis-tools",
    "fn-load-model",
    "fn-audio-duration",
    "fn-predict-recording",
    "fn-filter-detections",
    "xeno-data",
    "fn-load-catalog",
    "fn-local-sample",
)


class AnalysisTest(TestCase):
    def test_reads_audio_and_filters_predictions(self) -> None:
        # Проверяем основной сценарий на WAV с готовым ответом BirdNET.
        raw = pd.DataFrame(
            [
                (0, 3, "Turdus merula_Common Blackbird", 0.3),
                (0, 3, "Parus major_Great Tit", 0.2),
            ],
            columns=study.DETECTION_COLUMNS,
        )
        model = Mock()
        model.predict.return_value.unprocessable_inputs = []
        model.predict.return_value.to_dataframe.return_value = raw

        with (
            TemporaryDirectory() as directory,
            patch.object(study, "load_model", return_value=model),
        ):
            audio = Path(directory) / "sample.wav"
            sf.write(str(audio), [0.0] * 8000, 8000)
            duration, detections = study.predict_recording(audio)
            kept = study.filter_detections(detections, 0.3)

        self.assertEqual(duration, 1.0)
        self.assertEqual(kept["scientific_name"].tolist(), ["Turdus merula"])
        self.assertEqual(kept["common_name"].tolist(), ["Common Blackbird"])

    def test_rejects_a_damaged_recording(self) -> None:
        # Файл с расширением WAV должен содержать читаемое аудио.
        with TemporaryDirectory() as directory:
            audio = Path(directory) / "broken.wav"
            audio.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "Could not open"):
                study.audio_duration(audio)

    def test_downloads_example_without_local_data(self) -> None:
        # С пустой папкой данных ноутбук берёт пример из встроенного каталога.
        stream = BytesIO()
        sf.write(stream, [0.0] * 8000, 8000, format="WAV")
        stream.seek(0)
        with (
            TemporaryDirectory() as directory,
            patch.object(study, "DATA_DIR", Path(directory)),
            patch.object(study, "SAMPLES_DIR", Path(directory) / "samples"),
            patch.object(study, "urlopen", return_value=stream),
        ):
            row = next(
                row
                for row in study.load_catalog()
                if row["recording_id"] == "XC1137816"
            )
            audio = study.local_sample(row)
            self.assertEqual(study.audio_duration(audio), 1.0)

    def test_recovers_when_the_kernel_directory_is_removed(self) -> None:
        # Если рабочая папка исчезла, ядро возвращается в корень проекта.
        with TemporaryDirectory() as directory:
            project = Path(directory).resolve()
            (project / "data").mkdir()
            (project / "data" / "metadata.csv").touch()
            notebook_dir = project / "jupyter-notebooks"
            notebook_dir.mkdir()

            with (
                patch.object(sys, "prefix", str(project / ".venv")),
                chdir(notebook_dir),
            ):
                notebook_dir.rmdir()
                self.assertEqual(study.notebook_directory(), project)
                self.assertEqual(Path.cwd(), project)
