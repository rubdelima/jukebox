"""API síncrona com operações fora do event loop e uma inferência por vez."""
import os
import secrets
import logging

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Response

from jukebokx.voice import BusyError, SpeechRequest, VoiceEngine


def create_app(engine=None, api_key=None, shutdown_callback=None):
    engine = engine or VoiceEngine()
    token = api_key if api_key is not None else os.getenv("JUKEBOKX_API_KEY", "")
    app = FastAPI(title="Jukebokx Voice", version="0.1.0")
    app.state.engine = engine

    def authorize(authorization: str = Header(default="")):
        if token and not secrets.compare_digest(authorization, f"Bearer {token}"):
            raise HTTPException(401, "Invalid or missing Bearer token.")

    @app.middleware("http")
    async def no_cache(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    def run(operation):
        try:
            return operation()
        except BusyError as exc:
            raise HTTPException(409, str(exc)) from exc
        except Exception as exc:
            # Não inclui o texto de entrada ou detalhes de caminhos na resposta.
            logging.getLogger(__name__).exception("OmniVoice model operation failed")
            raise HTTPException(503, "Model failure. Check installation, cache, device and memory; see README.md or run voice-server in the foreground.") from exc

    @app.get("/health", dependencies=[Depends(authorize)])
    def health():
        return engine.status()

    @app.post("/model/load", dependencies=[Depends(authorize)])
    def load():
        return run(engine.load)

    @app.post("/model/unload", dependencies=[Depends(authorize)])
    def unload():
        return run(engine.unload)

    if shutdown_callback is not None:
        @app.post("/server/shutdown", dependencies=[Depends(authorize)])
        def shutdown(background: BackgroundTasks):
            background.add_task(shutdown_callback)
            return {"stopping": True}

    @app.post("/v1/audio/speech", dependencies=[Depends(authorize)],
              responses={200: {"content": {"audio/wav": {}}}}, response_class=Response)
    def speech(request: SpeechRequest):
        wav, metrics = run(lambda: engine.synthesize(request))
        return Response(wav, media_type="audio/wav", headers={
            "X-Sample-Rate": str(metrics["sample_rate"]),
            "X-Audio-Duration": f'{metrics["duration_s"]:.4f}',
            "X-Generation-Seconds": f'{metrics["elapsed_s"]:.4f}',
            "X-RTF": f'{metrics["rtf"]:.4f}',
            "X-Voice-Mode": metrics["voice_mode"],
            "X-Reference-Seconds": f'{metrics["reference_preparation_s"]:.4f}',
        })

    return app


app = create_app()
