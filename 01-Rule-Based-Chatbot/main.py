
import re

# STEP 1: Define chatbot intents and responses

intents = {
    "greeting": {
        "patterns": [r"\bhello\b", r"\bhi\b", r"\bhey\b"],
        "response": "Hello! How can I help you?"
    },

    "python": {
        "patterns": [r"\bpython\b", r"\bprogramming\b"],
        "response": "Python is a popular programming language used in AI, automation and web development."
    },

    "artificial_intelligence": {
        "patterns": [r"\bartificial intelligence\b", r"\bai\b"],
        "response": "AI stands for Artificial Intelligence. It enables computers to perform tasks that normally require human intelligence."
    },

    "help": {
        "patterns": [r"\bhelp\b", r"\bwhat can you do\b"],
        "response": "I can answer questions about greetings, Python and Artificial Intelligence."
    },

    "general": {
        "patterns": [
            r"\bhow are you\b",
            r"\bwhat is your name\b",
            r"\bthank you\b",
            r"\bwho are you\b"
        ],
        "response": "I am your AI virtual assistant. I am here to help you!"
    },


    "goodbye": {
        "patterns": [r"\bbye\b", r"\bgoodbye\b", r"\bexit\b"],
        "response": "Goodbye! Have a great day."
    }
}


# STEP 2: Create chatbot function

def chatbot(user_message):

    message = user_message.lower().strip()

    for intent, data in intents.items():

        for pattern in data["patterns"]:

            if re.search(pattern, message):

                return intent, data["response"]

    return "unknown", "Sorry, I don't understand that. Please try another question."


# STEP 3: Start chatbot

print("=" * 40)
print("          AI CHATBOT")
print("=" * 40)

print("Hello! Welcome to our AI chatbot.")
print("Type 'bye' to exit.")

# STEP 4: Conversation loop

while True:

    user_input = input("\nYou: ")

    intent, response = chatbot(user_input)

    print("Bot:", response)

    if intent == "goodbye":
        break
