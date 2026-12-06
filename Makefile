.PHONY: run install yolo fastsam sam mask2former help

install:
	uv sync

run:
	@printf '1. YOLO\n2. FastSAM\n3. SAM 2.1\n4. Mask2Former\n'; \
	printf 'Choose a model: '; read choice; \
	case "$$choice" in \
		1) $(MAKE) yolo ;; \
		2) $(MAKE) fastsam ;; \
		3) $(MAKE) sam ;; \
		4) $(MAKE) mask2former ;; \
		*) echo "Invalid choice"; exit 1 ;; \
	esac

yolo:
	uv run python src/from_YOLO.py

fastsam:
	uv run python src/from_FASTSAM.py

sam:
	uv run python src/from_SAM.py

mask2former:
	uv run python src/from_Mask2Former.py

help:
	@echo "make install | make run | make yolo | make fastsam | make sam | make mask2former"
