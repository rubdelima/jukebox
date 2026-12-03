"""Player com bytes em memória; o notebook deve ser salvo sem widget state."""
import os
import threading
import time

import httpx
import ipywidgets as w

from jukebokx.voice import SpeechRequest, VoiceEngine


class VoiceLab:
    def __init__(self, base_url="", engine=None, port=8765):
        self.base_url = base_url.rstrip("/")
        self.engine = engine or VoiceEngine()
        self.port = port
        self.server = None
        self.thread = None
        self.text = w.Textarea(value="Olá! Eu sou a voz do Jukebokx. Vamos ouvir uma música?",
                               description="Texto:", layout=w.Layout(width="95%", height="100px"))
        self.instruct = w.Text(value="", description="Voz:", placeholder="Ex.: female, low pitch")
        self.voice_choice = w.Dropdown(
            options=[("Automática", ""), ("Feminina", "female"),
                     ("Masculina", "male"), ("Masculina grave", "male, very low pitch"),
                     ("Sussurrada", "whisper")],
            value="", description="Tipo de voz:", style={"description_width": "initial"})
        self.voice_choice.observe(lambda change: setattr(self.instruct, "value", change["new"]), names="value")
        self.speed = w.FloatSlider(value=1, min=0.5, max=2, step=0.1, description="Velocidade:")
        self.steps = w.Dropdown(options=[("Rápida", 8), ("Equilibrada (recomendada)", 16),
                                         ("Mais detalhada", 32), ("Mais demorada", 64)],
                                value=16, description="Geração:")
        self.language = w.Text(value="pt", description="Idioma:")
        self.player = w.Audio(value=b"", format="wav", autoplay=False)
        self.message = w.Label(value="Escreva a frase e clique em Gerar voz. Depois aperte ▶ no player.")
        self.buttons = []
        actions = [("Gerar voz", self.generate), ("Limpar áudio", self.clear),
                   ("Carregar modelo", self.load), ("Descarregar modelo", self.unload),
                   ("Iniciar API", self.start_api), ("Parar API", self.stop_api)]
        for title, callback in actions:
            button = w.Button(description=title)
            button.on_click(self._wrap(callback))
            self.buttons.append(button)
        self.buttons[0].button_style = "success"
        self.buttons[0].icon = "play"
        self.buttons[3].description = "Encerrar teste"
        self.buttons[3].layout.width = "150px"
        self.view = w.VBox([
            self.text, self.voice_choice,
            w.HTML("<small>Escolha uma voz para experimentar ou deixe Automática.</small>"),
            self.speed,
            w.HTML("<small>1 = normal · 0,8 = mais devagar · 1,2 = mais rápido.</small>"),
            self.steps,
            w.HTML("<small>Comece com Equilibrada. Mais detalhada leva mais tempo e pode melhorar a fala.</small>"),
            w.HBox(self.buttons[:2]), self.player, self.message, self.buttons[3],
        ])

    def _wrap(self, action):
        def callback(_):
            for button in self.buttons:
                button.disabled = True
            try:
                action()
            except Exception as exc:
                self.message.value = f"{type(exc).__name__}: {exc}"
            finally:
                for button in self.buttons:
                    button.disabled = False
        return callback

    def _remote(self, method, path, **kwargs):
        token = os.getenv("JUKEBOKX_API_KEY", "")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        response = httpx.request(method, self.base_url + path, headers=headers, timeout=300, **kwargs)
        response.raise_for_status()
        return response

    def generate(self):
        self.clear()
        self.message.value = "Gerando… a primeira chamada inclui download e carga do modelo."
        request = SpeechRequest(text=self.text.value, language=self.language.value,
                                instruct=self.instruct.value or None,
                                speed=self.speed.value, num_step=self.steps.value)
        if self.base_url:
            response = self._remote("POST", "/v1/audio/speech", json=request.model_dump())
            self.player.value = response.content
            self.message.value = (f'Pronto! Aperte ▶ para ouvir. '
                                  f'Gerado em {response.headers.get("X-Generation-Seconds")} segundos.')
        else:
            wav, metrics = self.engine.synthesize(request)
            self.player.value = wav
            self.message.value = f'Pronto! Aperte ▶ para ouvir. Gerado em {metrics["elapsed_s"]:.2f} segundos.'

    def clear(self):
        self.player.value = b""
        self.message.value = "Áudio removido do player."

    def load(self):
        result = self._remote("POST", "/model/load").json() if self.base_url else self.engine.load()
        self.message.value = "Modelo pronto para gerar voz."

    def unload(self):
        self.clear()
        result = self._remote("POST", "/model/unload").json() if self.base_url else self.engine.unload()
        self.message.value = "Teste encerrado. Áudio limpo e modelo liberado da memória."

    def start_api(self):
        if self.base_url:
            raise RuntimeError("Modo remoto: inicie a API na máquina que hospeda o modelo.")
        if self.thread and self.thread.is_alive():
            self.message.value = f"API já ativa em http://127.0.0.1:{self.port}/docs"
            return
        import uvicorn
        from jukebokx.api import create_app
        self.server = uvicorn.Server(uvicorn.Config(create_app(self.engine), host="127.0.0.1",
                                                   port=self.port, log_level="warning", access_log=False))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 5
        while self.thread.is_alive() and not self.server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        if not self.server.started:
            self.server.should_exit = True
            raise RuntimeError("A API não iniciou; verifique se a porta está em uso.")
        self.message.value = f"API ativa: http://127.0.0.1:{self.port}/docs (mesmo modelo do player)."

    def stop_api(self):
        if self.server:
            self.server.should_exit = True
        if self.thread:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError("Há uma operação em andamento; aguarde e tente parar novamente.")
        self.message.value = "API parada. Use Descarregar modelo para liberar memória."
