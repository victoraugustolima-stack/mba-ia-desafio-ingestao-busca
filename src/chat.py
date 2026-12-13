from search import search_prompt

EXIT_COMMANDS = {"sair", "exit", "quit"}


def main():
    try:
        chain = search_prompt()
    except Exception as error:
        print(f"Não foi possível iniciar o chat: {error}")
        return

    print("Faça sua pergunta (ou digite 'sair' para encerrar):\n")

    while True:
        try:
            question = input("PERGUNTA: ").strip()
            if not question:
                continue
            if question.lower() in EXIT_COMMANDS:
                break
            print(f"RESPOSTA: {chain.invoke(question).strip()}\n\n---\n")
        except (KeyboardInterrupt, EOFError):
            print()
            break
        except Exception as error:
            print(f"Erro ao responder: {error}\n")


if __name__ == "__main__":
    main()
