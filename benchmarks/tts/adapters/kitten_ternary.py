"""Official KittenTTS2 Python reference runtime with compact emb4/student_w4.

This unpacks ternary LM weights into bf16 torch tensors: disk bits are not runtime
arithmetic bits. The separate official C++ runtime needs its own benchmark.
"""
import re
import time
from .base import AudioResult, BaseAdapter, UnsupportedControl

TAGS = {'happy': 'joyful', 'excited': 'excited', 'sad': 'sad', 'angry': 'angry',
        'anxious': 'nervous', 'surprised': 'surprised', 'serious': 'stern'}
EVENTS = {'laughter': 'laugh', 'sigh': 'sigh', 'hesitation': 'um'}


class Adapter(BaseAdapter):
    def load(self):
        import torch
        from kittenml import KittenTTS
        torch.set_num_threads(self.threads)
        self.voices = {'en': 'Bruno', 'pt': 'PortugueseGrandpaFarm'}
        self.voices.update(self.options.get('voices', {}))
        self.model = KittenTTS(str(self.model_dir), device=self.device,
                               weights=self.options.get('quantization', 'emb4'),
                               decoder=self.options.get('decoder', 'student_w4'),
                               cache_dir=str(self.model_dir / 'auxiliary-cache'))

    def synthesize(self, text, language, condition='neutral', **case):
        if case.get('emotion_sequence'):
            raise UnsupportedControl('No documented native within-utterance emotion sequence')
        language = {'pt-br': 'pt', 'pt-BR': 'pt', 'pt_BR': 'pt', 'en-US': 'en'}.get(language, language)
        if language not in self.voices or condition not in {'neutral', *TAGS}:
            raise UnsupportedControl('Condition has no documented KittenTTS2 tag')
        if float(case.get('speed', 1.0)) != 1.0:
            raise UnsupportedControl('KittenTTS2 has no speed parameter')
        event = case.get('event')
        if event and event not in EVENTS:
            raise UnsupportedControl('Event has no exact documented KittenTTS2 mechanism')
        if event:
            tag = '<' + EVENTS[event] + '>'
            position = case.get('event_position', 'before_text')
            if position == 'after_first_sentence':
                match = re.search(r'[.!?](?:\s|$)', text)
                if not match:
                    raise UnsupportedControl('after_first_sentence needs sentence punctuation')
                text = text[:match.end()].rstrip() + ' ' + tag + ' ' + text[match.end():].lstrip()
            elif position == 'before_text':
                text = tag + (' ' + text if text else '')
            else:
                raise UnsupportedControl('Unknown event_position')
        if condition != 'neutral':
            text = '[' + TAGS[condition] + '] ' + text
        params = dict(case.get('native_parameters', {}))
        allowed = {'temperature', 'top_k', 'top_p', 'min_p', 'max_new_tokens', 'preset'}
        if set(params) - allowed:
            raise UnsupportedControl('Unknown native KittenTTS2 parameter')
        params.setdefault('preset', self.options.get('preset', 'stable'))
        started = time.perf_counter()
        # Built-in artifacts avoid ASR/cloning; report first-time conditioning cost.
        prep_started = time.perf_counter()
        self.model._voice_reference(self.voices[language])
        prep = time.perf_counter() - prep_started
        chunks, first = [], None
        for chunk in self.model.generate_stream(text, voice=self.voices[language],
                normalize=language == 'en', **params):
            if first is None:
                first = time.perf_counter() - started
            chunks.append(chunk)
        audio = self.model._join(chunks)
        return AudioResult(audio, self.model.sample_rate, first_audio_s=first,
            reference_preparation_s=prep, extra={'voice': self.voices[language], 'native_text': text,
            'native_parameters': params, 'streaming_unit': 'native complete text chunk',
            'condition_mapping': TAGS.get(condition)})

    def metadata(self):
        return {'runtime': 'official kittenml PyTorch reference, source c9b0694', 'execution_device': self.device,
                'parameters': 1700000000, 'quantization': self.options.get('quantization', 'emb4'),
                'runtime_precision': 'bf16 unpacked language model, decoder mixed weights/fp32 arithmetic',
                'decoder': self.options.get('decoder', 'student_w4'),
                'voices': getattr(self, 'voices', {}), 'conditions': ['neutral', *TAGS],
                'condition_mapping': TAGS, 'events': list(EVENTS),
                'native_pitch_control': 'UNSUPPORTED', 'emotion_sequence': 'UNSUPPORTED',
                'unsupported_events': ['intense_laughter', 'breath', 'yawn', 'cough', 'whisper'],
                'native_control_tests': [
                    {'id': 'temperature-low', 'native_parameters': {'temperature': 0.6}},
                    {'id': 'temperature-high', 'native_parameters': {'temperature': 1.0}},
                    {'id': 'top-p-low', 'native_parameters': {'top_p': 0.6}},
                    {'id': 'top-p-high', 'native_parameters': {'top_p': 0.95}},
                    {'id': 'preset-expressive', 'native_parameters': {'preset': 'expressive'}}]}
