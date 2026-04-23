from graph.debate_graph import run_debate

if __name__ == "__main__":
    topic = "Should universities ban the use of AI tools like ChatGPT for student assignments?"
    run_debate(topic, max_rounds=4)   # you can change number of rounds