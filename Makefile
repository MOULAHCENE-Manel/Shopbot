.PHONY: install db chat api test lint eval docker

install:   ## Installe le projet + outils de dev
	pip install -e ".[dev]"

db:        ## (Re)crée la base de démo
	python -m shopbot.db

chat:      ## Discute avec Léa dans le terminal
	python -m shopbot.cli --debug

api:       ## Lance l'API + l'interface web sur http://localhost:8000
	uvicorn shopbot.api:app --reload

test:      ## Tests unitaires (sans LLM)
	pytest -v

lint:
	ruff check .

eval:      ## Évalue le comportement de l'agent avec le vrai LLM
	python -m shopbot.evaluate -v

docker:    ## Lance tout avec Docker
	docker compose up --build
