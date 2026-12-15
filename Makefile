.PHONY: setup lint format test feasibility data process detect ml analyze figures release paper all

UV ?= uv

setup:
	$(UV) sync --frozen --dev || $(UV) sync --dev

lint:
	$(UV) run ruff check src tests

format:
	$(UV) run ruff format src tests

test:
	$(UV) run pytest

feasibility:
	$(UV) run python -m gnss_adsb.download.feasibility

data:
	@echo "Not yet implemented (scheduled for M2/M3)."

process:
	$(UV) run python -m gnss_adsb.parse.pipeline
	$(UV) run python -m gnss_adsb.clean.qa

detect:
	$(UV) run python -m gnss_adsb.detect.jamming
	$(UV) run python -m gnss_adsb.analyze.compare_baselines
	$(UV) run python -m gnss_adsb.detect.spoofing
	$(UV) run python -m gnss_adsb.detect.ml_detectors

ml:
	$(UV) run python -m gnss_adsb.detect.ml_detectors

analyze:
	$(UV) run python -m gnss_adsb.analyze.study_analysis

figures:
	$(UV) run python -m gnss_adsb.viz.figures
	$(UV) run python -m gnss_adsb.viz.interactive_map

release:
	$(UV) run python -m gnss_adsb.release.package

paper:
	$(UV) run python -m gnss_adsb.release.check_paper --compile

all: setup process detect analyze figures release paper
