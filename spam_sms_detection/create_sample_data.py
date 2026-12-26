import pandas as pd
import os

spam = [
    "WINNER!! You have won a $1000 gift card. Click here to claim now!",
    "Urgent: Your bank account will be closed. Verify your PIN immediately at http://bit.ly/fakebank",
    "Free entry in a 2 million prize draw. Text YES to 12345 to enter",
    "Congratulations! You've been selected for a free vacation to Bahamas. Call now",
    "Your PayPal payment of $450 was suspicious. Confirm identity at secure-paypal-update.com",
    "Make money fast! Work from home earn $5000 weekly. No experience needed",
    "Congrats you won an iPhone 15. Click link to claim your prize today",
    "WARNING: Your account will be suspended unless you verify your SSN now",
    "Earn $300 daily by sharing your opinion. Sign up free today",
    "You have a pending delivery. Pay redelivery fee at track-package-now.com",
    "Hot singles in your area want to meet you tonight. Reply now",
    "Your credit card limit has been increased. Confirm at fake-bank-alert.net",
    "Get cheap prescription drugs without prescription. Order now",
    "This is your final notice. Pay your overdue bill immediately",
    "You are our lucky winner. Claim your reward at winprize.com",
]

ham = [
    "Hey, are we still on for dinner tonight at 7?",
    "Can you pick up milk on your way home?",
    "Meeting rescheduled to tomorrow at 10 AM. See you there",
    "Thanks for your help with the project yesterday",
    "Don't forget to call your mom on her birthday",
    "The movie starts at 8 PM. Let me know if you can make it",
    "I'll be late for dinner, stuck in traffic",
    "Happy birthday! Hope you have a great day",
    "Can you send me the presentation slides when you get a chance?",
    "Gym class is canceled today. See you tomorrow",
    "What time does the store close on Sundays?",
    "Lunch at noon? Same place as usual",
    "Thanks for the gift, I love it",
    "Flight is delayed by 2 hours. I'll update you",
    "Can you review my document before Friday?",
]

rows = []
for i, t in enumerate(spam):
    rows.append({"label": "spam", "text": t, "id": f"s{i}"})
for i, t in enumerate(ham):
    rows.append({"label": "ham", "text": t, "id": f"h{i}"})

df = pd.DataFrame(rows)
os.makedirs("data", exist_ok=True)
df.to_csv("data/spam.csv", index=False)
print(f"Saved {len(df)} messages to data/spam.csv ({len(spam)} spam, {len(ham)} ham)")
