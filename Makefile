.PHONY: setup download up down restart logs train infer bash-backend clean

setup:
	bash scripts/setup.sh

download:
	bash scripts/download_models.sh

up:
	bash scripts/run.sh

down:
	docker-compose down

restart:
	docker-compose down && bash scripts/run.sh

logs:
	docker-compose logs -f

train:
	bash scripts/train.sh $(target)

infer:
	bash scripts/infer.sh $(path)

bash-backend:
	docker exec -it visionir-backend /bin/bash

clean:
	docker-compose down -v
	rm -rf data/uploads/* data/outputs/* data/reports/* logs/*