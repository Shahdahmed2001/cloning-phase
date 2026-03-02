
from langchain_ollama import ChatOllama
from langchain.messages import HumanMessage, AIMessage, SystemMessage
from controllers import TTSController,LLMController
import os


def main():
    # Setup voice reference
    audio_path = r"D:\Education\Voice & Shield\Audio-Cloning-Detection\server\src\infrastructure\tts\tts_module\samples\jo.wav"
    transcript = "So I just tried Neuphonic and I'm genuinely impressed. It's super responsive, it sounds clean, supports voice cloning, and the agent feature is fun to play with too. Highly recommend it for podcasts, conversations, or even just messing around with voiceovers."
    # Verify audio file exists
    if not os.path.exists(audio_path):
        print(f"✗ Audio file not found: {audio_path}")
        print("Please check the path and try again")
        return
    
    print("\n" + "="*80)
    print("LLM and TTS Conversation Test")
    print("="*80 + "\n")
    
    # Initialize tools
  
    tts = TTSController()
    llm = LLMController(system_message="You are a ai assistant that helps users with their queries.")
    
    llm_connected = llm.setup()
    tts_connected = tts.setup(ref_audio_path=audio_path,ref_text_content=transcript)

    if not llm_connected:
        print("✗ LLM setup failed, exiting test")
        return
    if not tts_connected:
        print("✗ TTS setup failed, exiting test")
        return
    print("✓ LLM and TTS initialized\n")
    
    # Test queries
    queries = [
        "describe the moon in 15 words",
        "tell me a short story about a brave knight",
    ]
    
    
    print("\n" + "="*80)
    print("STARTING CONVERSATION TEST")
    print("="*80 + "\n")
    
    # Process each query
    for i, query in enumerate(queries, 1):
        print(f"\n{'─'*80}")
        print(f"QUERY {i}/{len(queries)}")
        print(f"{'─'*80}")
        print(f"User: {query}")
        
        try:

            
            # Get LLM response
            response = llm.generate_response(query)
            print(f"Assistant: {response}")

            tts.speak(response)
        except Exception as e:
            print(f"✗ Error processing query: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("\n" + "="*80)
    print("TEST COMPLETED")
    print("="*80 + "\n")
    # Cleanup
    print("Cleaning up...")
    llm.cleanup()
    tts.cleanup()
    print("✓ Done!")


if __name__ == "__main__":
    main()