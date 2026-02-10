import speech_recognition as sr
from translate import Translator 
from langdetect import detect
from transformers import pipeline

class main:
    def online_speech():
        r = sr.Recognizer()
        with sr.Microphone() as source:
            print(" Listening: ")
            audio = r.listen(source,phrase_time_limit=180)
            try :
                r.adjust_for_ambient_noise(source,duration=0.5)
                text = r.recognize_google(audio,language = "te-IN")
                print("user : {}".format(text))
                
                # language detection
                language = detect(text)
                print("language {}".format(language))
                
                # translate of the language
                translator = Translator(to_lang="en")
                translation = translator.translate(text)
                print("translated text {}".format(translation))
                
                #cost for the translate
                cost = len(text)
                print("cost of the translation {} $".format(cost*0.5))
                
                # emotion detect
                
                emotion = {
                    "happy": ["happy", "joyful", "elated", "content"],
                    "sad": ["sad", "depressed", "unhappy", "down"],
                    "angry": ["angry", "mad", "furious", "irritated"],
                    "neutral": ["neutral", "calm", "indifferent","hi","hello"]
                }
                
                for key in emotion :
                    if any (word in translation.lower() for word in emotion[key]):
                        print("Emotion : {}".format(key))
                        break
                    else:
                        print("Emotion Detected : Neutral")
                        break
                ## sammareization

                if len(translation.split()) > 10:
                    summary = pipeline("summarization", model="facebook/bart-large-cnn")
                    summary_ids = summary(translation, max_length=50, min_length=25, do_sample=False)

                    print("Summary: {}".format(summary_ids[0]['summary_text']))
                
                else:
                    print("Summary: {}".format(translation))
            except Exception as e:
                print("Error: {}".format(e))
            
            
if __name__ == "__main__":
   text=main.online_speech()
         