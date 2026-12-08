.PHONY: test demo bench fuzz replay-check serve

PYTHONPATH := src

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) python3 -m wafer_probe_stat.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) python3 -m wafer_probe_stat.cli bench --items 600

fuzz:
	PYTHONPATH=$(PYTHONPATH) python3 -m wafer_probe_stat.cli fuzz --seed 42 --iterations 40

replay-check:
	PYTHONPATH=$(PYTHONPATH) python3 -m wafer_probe_stat.cli replay-check --wafers 30

serve:
	PYTHONPATH=$(PYTHONPATH) python3 -m wafer_probe_stat.cli serve --host 0.0.0.0 --port 8000
