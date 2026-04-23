from agents.optimist import get_optimist
from agents.skeptic import get_skeptic
from agents.ethicist import get_ethicist
from agents.fact_checker import get_fact_checker

topic = "Should AI completely replace human programmers?"

print("Testing Optimist:")
print(get_optimist().invoke(topic).content)
print("\n" + "="*50 + "\n")

print("Testing Skeptic:")
print(get_skeptic().invoke(topic).content)
print("\n" + "="*50 + "\n")

print("Testing Ethicist:")
print(get_ethicist().invoke(topic).content)
print("\n" + "="*50 + "\n")

print("Testing Fact-Checker:")
print(get_fact_checker().invoke(topic).content)