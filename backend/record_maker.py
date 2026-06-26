import os
import csv
import random
import datetime

# Directory for photos (adjust if needed)
photos_dir = r'Photos'
photo_files = sorted(os.listdir(photos_dir))  # Assuming photo files exist (mXXXX, fXXXX)

# Name lists
male_first_names = [
    "Ramesh", "Suresh", "Amit", "Rajesh", "Vijay", "Arun", "Prakash", "Anil", "Deepak", "Rohit",
    "Sanjay", "Sunil", "Naveen", "Kiran", "Manoj"
]
female_first_names = [
    "Sita", "Rekha", "Pooja", "Anjali", "Kavita", "Sneha", "Priya", "Asha", "Divya", "Neha",
    "Meena", "Lata", "Komal", "Rani", "Geeta"
]
last_names = [
    "Patel", "Sharma", "Kumar", "Yadav", "Reddy", "Nair", "Das", "Singh", "Khan", "Iyer",
    "Bansal", "Chopra", "Pillai", "Verma", "Joshi"
]

# Common Indian crimes and IPC sections
crimes_with_ipc = {
    "Theft": [379, 411],
    "Murder": [302],
    "Kidnapping": [363, 364],
    "Fraud": [420],
    "Assault": [352, 323],
    "Cyber Crime": [66],
    "Drug Trafficking": [21, 22],
    "Domestic Violence": [498],
    "Burglary": [457, 380],
    "Rioting": [147, 148],
    "Extortion": [383, 384],
    "Forgery": [465, 468]
}

locations = [
    "Mumbai, Maharashtra", "Pune, Maharashtra", "Delhi", "Bengaluru, Karnataka",
    "Hyderabad, Telangana", "Chennai, Tamil Nadu", "Kolkata, West Bengal",
    "Ahmedabad, Gujarat", "Jaipur, Rajasthan", "Lucknow, Uttar Pradesh",
    "Nagpur, Maharashtra", "Indore, Madhya Pradesh"
]

arrest_statuses = ["Arrested", "Wanted", "Under Trial"]

# CSV output file
output_file = "criminal_records.csv"

records = []
used_names = set()

# Generate records
for i, file in enumerate(photo_files):
    if not file.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue

    gender = "Female" if file.startswith("f") else "Male"
    first_name = random.choice(female_first_names if gender == "Female" else male_first_names)
    last_name = random.choice(last_names)
    full_name = f"{first_name} {last_name}"

    # Ensure unique names
    while full_name in used_names:
        first_name = random.choice(female_first_names if gender == "Female" else male_first_names)
        last_name = random.choice(last_names)
        full_name = f"{first_name} {last_name}"
    used_names.add(full_name)

    crime_type = random.choice(list(crimes_with_ipc.keys()))
    ipc_sections = crimes_with_ipc[crime_type]
    no_of_crimes = random.randint(1, 5)
    location_of_crime = random.choice(locations)
    arrest_status = random.choice(arrest_statuses)
    punishment_duration = f"{random.randint(1, 10)} years" if arrest_status == "Arrested" else "Pending"
    date_of_last_crime = datetime.date.today() - datetime.timedelta(days=random.randint(30, 2000))

    record = {
        "criminal_id": f"CRIM_{i+1:03d}",
        "name": full_name,
        "gender": gender,
        "age": random.randint(18, 60),
        "photo_path": os.path.join(photos_dir, file),
        "crime_type": crime_type,
        "ipc_sections": ', '.join(map(str, ipc_sections)),
        "no_of_crimes": no_of_crimes,
        "location_of_crime": location_of_crime,
        "date_of_last_crime": date_of_last_crime.strftime("%Y-%m-%d"),
        "arrest_status": arrest_status,
        "punishment_duration": punishment_duration
    }

    records.append(record)

# If there are fewer photos, pad random entries to reach at least 150 records
while len(records) < 150:
    fake = random.choice(records).copy()
    fake["criminal_id"] = f"CRIM_{len(records)+1:03d}"
    records.append(fake)

# Write to CSV
with open(output_file, "w", newline='', encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

print(f"{len(records)} criminal records saved to {output_file}")
