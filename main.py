import os
import json
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field


load_dotenv()

class SentimentResult(BaseModel):
    sentiment: str = Field(description="The sentiment label: Positive, Negative, or Neutral")

class ReasoningResult(BaseModel):
    sentiment: str = Field(description="The sentiment label: Positive, Negative, or Neutral")
    explanation: str = Field(description="A clear explanation of why this sentiment was chosen")

class SentimentAnalysisOutput(BaseModel):
    readable: SentimentResult = Field(description="Only the final sentiment label")
    reasoning: ReasoningResult = Field(description="The sentiment label and explanation")

def analyze_sentiment(text_input):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env file")

    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0
    )

  
    parser = PydanticOutputParser(pydantic_object=SentimentAnalysisOutput)

    prompt = PromptTemplate(
        template="Analyze the sentiment of the following text.\n{format_instructions}\n\nText: {text}\n",
        input_variables=["text"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )


    chain = prompt | llm | parser

   
    try:
        result = chain.invoke({"text": text_input})
        return result
    except Exception as e:
        print(f"Error during analysis: {e}")
        return None

if __name__ == "__main__":
    print("--- Gemini 2.5 Sentiment Analysis ---")
    

    example_text = "I absolutely love this new feature! It makes everything so much easier."
    print(f"\nRunning hardcoded example: '{example_text}'")
    result = analyze_sentiment(example_text)
    
    if result:
        
        output_file = "output.json"
        with open(output_file, "w") as f:
            f.write(result.model_dump_json(indent=2))
        print(f"Analysis saved to {output_file}")
        print(result.model_dump_json(indent=2))

    while True:
        user_text = input("\nEnter text to analyze (or 'q' to quit): ")
        if user_text.lower() == 'q':
            break
        
        result = analyze_sentiment(user_text)
        if result:
            print(result.model_dump_json(indent=2))
        
            with open("output.json", "w") as f:
                f.write(result.model_dump_json(indent=2))
