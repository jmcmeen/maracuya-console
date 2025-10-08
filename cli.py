from transformers import pipeline

print("Loading language detection model...")
lang_detect = pipeline("text-classification", model="qanastek/51-languages-classifier")
en2es = pipeline("translation", model="Helsinki-NLP/opus-mt-en-es")
es2en = pipeline("translation", model="Helsinki-NLP/opus-mt-es-en")
pipe = pipeline("text-to-speech", model="suno/bark-small")

class ConsolePrompt:
    def __init__(self):
        self.running = True
        """Load translation models"""

    def maracuya(self):
        print("""
 ███╗   ███╗ █████╗ ██████╗  █████╗  ██████╗██╗   ██╗██╗   ██╗ █████╗ 
 ████╗ ████║██╔══██╗██╔══██╗██╔══██╗██╔════╝██║   ██║╚██╗ ██╔╝██╔══██╗
 ██╔████╔██║███████║██████╔╝███████║██║     ██║   ██║ ╚████╔╝ ███████║
 ██║╚██╔╝██║██╔══██║██╔══██╗██╔══██║██║     ██║   ██║  ╚██╔╝  ██╔══██║
 ██║ ╚═╝ ██║██║  ██║██║  ██║██║  ██║╚██████╗╚██████╔╝   ██║   ██║  ██║
 ╚═╝     ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝ ╚═════╝    ╚═╝   ╚═╝  ╚═╝
 para ti.-------------------------------------------------------------
              """)
        
    def run(self):
        self.maracuya()

        while self.running:
            try:
                user_input = input(">>> ").strip()
                
                if not user_input:
                    exit()

                result = lang_detect(user_input)

                if result[0]["label"] == "en-US":
                    result = en2es(user_input)[0]["translation_text"]
                    audio = pipe(result)
                else:
                    result = es2en(user_input)[0]["translation_text"]
                    audio = pipe(result)

                print(f"{result}")
            except KeyboardInterrupt:
                exit()
            except EOFError:
                print("\nGoodbye!")
                break

def main():
    """Entry point of the program"""
    prompt = ConsolePrompt()
    prompt.run()

if __name__ == "__main__":
    main()