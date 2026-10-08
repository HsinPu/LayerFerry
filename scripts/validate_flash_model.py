"""Load the actual Q2_0 model and validate real local OpenAI HTTP generation.

This owns a temporary loopback server, writes ignored reports, and unloads the
engine after shutdown. It is a short correctness smoke test, not a benchmark.
"""
from __future__ import annotations
import argparse,json,logging,re,socket,sys,time
from datetime import datetime,timezone
from pathlib import Path
from threading import Thread
import httpx
import uvicorn
from layerferry.config import load_config
from layerferry.runtime.runner import Engine
from layerferry.serving.api import create_app

ROOT=Path(__file__).resolve().parents[1]


def configure_console_encoding():
    """Keep model Unicode output independent of Windows legacy console code pages."""
    for stream in (sys.stdout, sys.stderr):
        if callable(getattr(stream, "reconfigure", None)):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def main(argv=None):
    configure_console_encoding()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/default.yaml")
    parser.add_argument("--report",type=Path,default=ROOT/"reports/flash-next-support/real-model.json")
    parser.add_argument("--timeout",type=float,default=1800.)
    parser.add_argument("--case",choices=("all","arithmetic","greeting"),default="all")
    args=parser.parse_args(argv)
    config=load_config(args.config)
    if config.model.adapter!="qwen4exp": parser.error("Requires qwen4exp adapter")
    if args.timeout<=0: parser.error("Timeout must be positive")
    with socket.socket() as probe: probe.bind((config.serving.host,config.serving.port))
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    engine=Engine(config);server=thread=None;errors=[]
    report={"started_at":datetime.now(timezone.utc).isoformat(),"passed":False,"completed":False,
        "scope":"Actual complete Q2_0 shards; short non-thinking text; GPU experts; OpenAI HTTP and SSE",
        "config":config.to_dict(),"cases_selected":args.case,"tests":[]}
    started=time.monotonic()
    def save():
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    try:
        engine.load()
        report["load_seconds"]=time.monotonic()-started
        report["environment"]=engine.about()
        info=engine.store.inspect();info.pop("tensors",None)
        report["weights"]=info
        print("MODEL_READY",json.dumps({"load_seconds":report["load_seconds"],"resident_GiB":engine.model.resident_bytes/1024**3}),flush=True)
        save()
        server=uvicorn.Server(uvicorn.Config(create_app(engine,config),host=config.serving.host,
            port=config.serving.port,log_level="info",access_log=False,timeout_graceful_shutdown=10))
        def serve():
            try: server.run()
            except BaseException as error: errors.append(f"{type(error).__name__}: {error}")
        thread=Thread(target=serve,name="flash-validation-server",daemon=True);thread.start()
        deadline=time.monotonic()+60
        while not server.started:
            if not thread.is_alive() or errors: raise RuntimeError(f"Server startup failed: {errors}")
            if time.monotonic()>deadline: raise TimeoutError("Server readiness timeout")
            time.sleep(.1)
        base=f"http://{config.serving.host}:{config.serving.port}"
        with httpx.Client(base_url=base,timeout=args.timeout) as client:
            report["http_checks"]={}
            for route in ("/health","/v1/models","/api/about","/api/metrics","/"):
                response=client.get(route);response.raise_for_status()
                report["http_checks"][route]=response.status_code
            models=client.get("/v1/models").json()
            report["model_ids"] = [item["id"] for item in models["data"]]
            if report["model_ids"] != [engine.model_id]:
                raise RuntimeError("Only the supported Flash-Next model may be exposed")
            report["unsupported_model_checks"] = {}
            for legacy_id in ("layerferry-olmoe", "layerferry-qwen3-30b-a3b"):
                rejected = client.post("/v1/chat/completions", json={
                    "model": legacy_id, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1})
                if rejected.status_code != 404:
                    raise RuntimeError(f"Unsupported model was not rejected: {legacy_id}")
                report["unsupported_model_checks"][legacy_id] = rejected.status_code

            cases=[("arithmetic","1+1=? Reply only the number.",4,False),("greeting","你好",8,True)]
            if args.case != "all": cases=[case for case in cases if case[0]==args.case]
            for label,prompt,limit,stream in cases:
                print("BEGIN",label,flush=True)
                payload={"model":engine.model_id,"messages":[{"role":"user","content":prompt}],
                    "temperature":0,"max_tokens":limit,"seed":42,"stream":stream}
                t=time.monotonic();text="";usage=None;done=False;finish=None
                if stream:
                    payload["stream_options"]={"include_usage":True}
                    with client.stream("POST","/v1/chat/completions",json=payload) as response:
                        response.raise_for_status()
                        for line in response.iter_lines():
                            if not line.startswith("data: "): continue
                            data=line[6:]
                            if data=="[DONE]": done=True;continue
                            item=json.loads(data)
                            if "error" in item: raise RuntimeError(str(item["error"]))
                            if item.get("usage"): usage=item["usage"]
                            for choice in item.get("choices",[]):
                                delta=choice.get("delta",{}).get("content","")
                                text+=delta
                                if delta: print(delta,end="",flush=True)
                                if choice.get("finish_reason"): finish=choice["finish_reason"]
                    print(flush=True)
                    if not done or usage is None: raise RuntimeError("SSE missing DONE or usage")
                else:
                    response=client.post("/v1/chat/completions",json=payload);response.raise_for_status()
                    item=response.json();text=item["choices"][0]["message"]["content"]
                    usage=item["usage"];finish=item["choices"][0]["finish_reason"]
                    print(text,flush=True)
                record=client.get("/api/metrics").json().get("latest_request")
                ok=bool(re.fullmatch(r"\s*2[。.!]?\s*",text)) if label=="arithmetic" else any(s in text for s in ("你好","您好","嗨","Hello","hello"))
                report["tests"].append({"name":label,"prompt":prompt,"output":text,"passed":ok,"stream":stream,
                    "usage":usage,"finish_reason":finish,"wall_seconds":time.monotonic()-t,"request_metrics":record,
                    "engine_request_metrics":engine.metrics().get("latest_request")})
                save()
                if not ok: raise RuntimeError(f"Smoke answer failed: {label}: {text!r}")
        report["completed"]=True;report["passed"]=True
    except Exception as error:
        report["error"]=f"{type(error).__name__}: {error}"
        logging.exception("Flash-Next validation failed")
    finally:
        if server is not None: server.should_exit=True
        if thread is not None: thread.join(timeout=30)
        stopped=thread is None or not thread.is_alive()
        report["server_thread_stopped"]=stopped
        if stopped:
            try: engine.unload()
            except Exception as error:
                report["cleanup_error"]=f"{type(error).__name__}: {error}";report["passed"]=False
        else:
            report["passed"]=False;report["cleanup_error"]="Server thread did not stop"
        report["server_errors"]=errors
        if errors: report["passed"]=False
        report["final_engine_state"]=engine.status()
        report["elapsed_seconds"]=time.monotonic()-started
        report["finished_at"]=datetime.now(timezone.utc).isoformat()
        save()
    print(json.dumps({"passed":report["passed"],"report":str(args.report.resolve())}),flush=True)
    return 0 if report["passed"] else 1


if __name__=="__main__": raise SystemExit(main())
