import json,sys
from pathlib import Path
import numpy as np
import pytest

RUN=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RUN))
from event_policy import DSPEventRouter,Decision

def test_dsp_candidate_router_decisions_and_identity():
    r=DSPEventRouter(capacity=2)
    latent=bytes(range(16))
    assert r.route(sample_id="a",timestamp=10,dsp_candidate=False,valid_fraction=1,confidence_margin=1,latent=latent)==Decision.RETAIN
    assert r.route(sample_id="b",timestamp=20,dsp_candidate=True,valid_fraction=.1,confidence_margin=1,latent=latent)==Decision.DEFER
    assert r.route(sample_id="c",timestamp=30,dsp_candidate=True,valid_fraction=1,confidence_margin=.5,latent=latent)==Decision.SEND
    assert r.last_sent_timestamp==30
    assert r.route(sample_id="d",timestamp=40,dsp_candidate=True,valid_fraction=1,confidence_margin=.5,latent=latent,delivery_ok=False)==Decision.DEFER
    assert r.queue[0].sample_id=="d" and r.queue[0].timestamp==40 and r.queue[0].latent==latent
    assert r.route(sample_id="d",timestamp=40,dsp_candidate=True,valid_fraction=1,confidence_margin=.5,latent=latent,delivery_ok=False)==Decision.DEFER
    assert r.route(sample_id="e",timestamp=50,dsp_candidate=True,valid_fraction=1,confidence_margin=.5,latent=latent,delivery_ok=False)==Decision.DEFER
    assert r.route(sample_id="f",timestamp=60,dsp_candidate=True,valid_fraction=1,confidence_margin=.5,latent=latent,delivery_ok=False)==Decision.DEFER
    assert len(r.queue)==2
    assert r.route(sample_id="g",timestamp=70,dsp_candidate=True,valid_fraction=1,confidence_margin=.5,latent=latent,delivery_ok=True)==Decision.SEND
    assert r.last_sent_sample_id=="d" and r.last_sent_timestamp==40
    assert [x.sample_id for x in r.queue]==["e","g"]

def test_report_and_test_vectors_are_locked_and_int8_only():
    q=json.loads((RUN/"quantization_report.json").read_text())
    v=json.loads((RUN.parent.parent.parent/"virtual-watch"/"firmware_final"/"generated"/"final_test_vectors.json").read_text())
    assert q["calibration_split"]=="train_only" and q["calibration_windows"]==512
    assert q["float_operators"]==[] and all(x["dtype"]=="int8" for x in q["input_tensors"])
    assert len(v["sample_ids"])==10 and v["held_out_test_only"] is True
    assert len(set(v["sample_ids"]))==10
