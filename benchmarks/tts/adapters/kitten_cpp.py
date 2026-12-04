"""Resident JSONL host around pinned official KittenTTS2 C++ CPU model/decoder.

Native synthesis is batch-only: no fabricated first-audio chunk measurement.
Generated temporary IEEE float32 WAVs use tmpfs when available, are returned as
original float samples and are deleted; the central worker saves evaluation WAVs.
"""
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

from .base import AudioResult, UnsupportedControl
from .kitten_ternary import Adapter as PythonAdapter, TAGS, EVENTS


class Adapter(PythonAdapter):
    def load(self):
        if self.device != 'cpu':
            raise ValueError('Official native TQ2_1 runtime is CPU-only')
        bench = Path(__file__).resolve().parents[1]
        binary = Path(self.options.get('binary', bench / 'vendor/kitten-tts-2-cpp/build/bin/kitten-tts-resident'))
        if not binary.is_file():
            raise FileNotFoundError(binary)
        self.voices = {'en': 'Bruno', 'pt': 'PortugueseGrandpaFarm'}
        self.voices.update(self.options.get('voices', {}))
        if 'languages' in self.options:
            languages = set(self.options['languages'])
            if not languages or not languages.issubset(self.voices):
                raise ValueError('languages must select a nonempty subset of en/pt')
            self.voices = {language: voice for language, voice in self.voices.items() if language in languages}
        self.temp = tempfile.TemporaryDirectory(prefix='jukebox-native-',
            dir='/dev/shm' if Path('/dev/shm').is_dir() else None)
        logs = bench / 'metrics/native_logs'
        logs.mkdir(parents=True, exist_ok=True)
        self.stderr_path = logs / (Path(self.temp.name).name + '.stderr.log')
        self.stderr = self.stderr_path.open('w')
        args = [str(binary), '--assets', str(self.model_dir), '--offline', '--jsonl',
                '--decoder', self.options.get('decoder', 'student_w4'),
                '--threads', str(self.threads), '--decoder-threads', str(self.threads),
                '--preset', self.options.get('preset', 'stable'), '--no-repack']
        if 'seed' in self.options:
            args += ['--seed', str(self.options['seed'])]
        self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.stderr, text=True, bufsize=1)
        self.ready = self._response()
        if self.ready.get('status') != 'READY':
            raise RuntimeError(f'Native host did not acknowledge READY: {self.ready}')

    def _response(self):
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f'Native host exited ({self.process.poll()}); see {self.stderr_path}')
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                # Model diagnostic logging is retained separately, not interpreted
                # as protocol state or audio.
                self.stderr.write('STDOUT: ' + line)
                self.stderr.flush()

    def synthesize(self, text, language, condition='neutral', **case):
        import soundfile as sf
        language = {'pt-br': 'pt', 'pt-BR': 'pt', 'pt_BR': 'pt', 'en-US': 'en'}.get(language, language)
        if language not in self.voices or condition not in {'neutral', *TAGS}:
            raise UnsupportedControl('No documented native language/emotion mechanism')
        if case.get('emotion_sequence'):
            raise UnsupportedControl('One leading emotion is documented; internal sequence unsupported')
        if float(case.get('speed', 1.0)) != 1.0:
            raise UnsupportedControl('No documented native speed parameter')
        event = case.get('event')
        if event:
            if event not in EVENTS:
                raise UnsupportedControl('No exact documented native event mechanism')
            tag = '<' + EVENTS[event] + '>'
            position = case.get('event_position', 'before_text')
            if position == 'after_first_sentence':
                match = re.search(r'[.!?](?:\s|$)', text)
                if not match:
                    raise UnsupportedControl('First sentence punctuation missing')
                text = text[:match.end()].rstrip() + ' ' + tag + ' ' + text[match.end():].lstrip()
            elif position == 'before_text':
                text = tag + (' ' + text if text else '')
            else:
                raise UnsupportedControl('Unknown native event position')
        if condition != 'neutral':
            text = '[' + TAGS[condition] + '] ' + text
        params = dict(case.get('native_parameters', {}))
        if set(params) - {'temperature', 'top_k', 'top_p', 'min_p', 'max_new_tokens', 'preset', 'seed'}:
            raise UnsupportedControl('Unknown native sampler parameter')
        params.setdefault('preset', self.options.get('preset', 'stable'))
        dest = Path(self.temp.name) / 'current.wav'
        request = dict(text=text, voice=self.voices[language], normalize=language == 'en',
                       native_parameters=params, output=str(dest))
        self.process.stdin.write(json.dumps(request, ensure_ascii=False) + '\n')
        self.process.stdin.flush()
        response = self._response()
        if response.get('status') == 'ERROR':
            raise RuntimeError(response.get('error', 'Native synthesis failed'))
        try:
            audio, rate = sf.read(dest, dtype='float32', always_2d=False)
        finally:
            dest.unlink(missing_ok=True)
        return AudioResult(audio, rate, first_audio_s=None, reference_preparation_s=0,
            extra={'voice': self.voices[language], 'native_text': text, 'native_parameters': params,
                   'native_report': response, 'native_stderr': str(self.stderr_path),
                   'streaming': 'unsupported: complete native batch response',
                   'condition_mapping': TAGS.get(condition),
                   'reference_preparation': 'precomputed voice conditioning read during load; no ASR/cloning'})

    def metadata(self):
        result = super().metadata()
        result.update(runtime='official KittenTTS2 C++ fork + resident JSONL lifecycle wrapper',
                      source_revision='2b9912e72245f5597c664d2be44a6e7ba0a3f293',
                      quantization='TQ2_1 ternary transformer weights; FP16 embedding; Q8_K activations',
                      runtime_precision='GGML mixed quantized CPU + LibTorch float32 decoder operators',
                      decoder='student_w4 TorchScript', streaming='UNSUPPORTED',
                      voices=self.voices, ready=self.ready, warmup_recommendation=2,
                      model_lifecycle='model+decoder loaded once before READY, resident across all requests',
                      timing_scope='worker timer includes text normalization, generation, IPC, tmpfs float32 WAV read; no audio effects',
                      cpp_source_changes='host lifecycle and JSONL IPC only; upstream model, sampler and decoder unchanged')
        return result

    def close(self):
        process = getattr(self, 'process', None)
        if process is not None and process.poll() is None:
            try:
                process.stdin.write('{"operation":"close"}\n')
                process.stdin.flush()
                process.wait(timeout=10)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                process.kill()
                process.wait()
        if hasattr(self, 'stderr'):
            self.stderr.close()
        if hasattr(self, 'temp'):
            self.temp.cleanup()
