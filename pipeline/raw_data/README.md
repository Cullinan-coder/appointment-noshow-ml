# Raw Data

This directory contains the competition input files. They are **not committed** to the repository due to competition data policies.

## Required Files

| File | Records | Description |
|------|---------|-------------|
| `appointments_train.csv` | 200,000 | Training appointments with `label_noshow` target |
| `appointments_test.csv` | 80,000 | Test appointments (for submission) |
| `patients.csv` | 30,000 | Patient demographics lookup |
| `clinics.csv` | 36 | Clinic metadata lookup |
| `sample_submission.csv` | 80,000 | Expected submission format |

## Data Dictionary

See [`colums_descriptions.txt`](colums_descriptions.txt) for full column descriptions.

## Key Columns

### appointments_train / appointments_test

| Column | Type | Description |
|--------|------|-------------|
| `appointment_id` | int | Unique appointment identifier |
| `patient_id` | int | Links to patients.csv |
| `clinic_id` | int | Links to clinics.csv |
| `specialty` | str | Medical specialty |
| `appointment_datetime` | datetime | Scheduled appointment time |
| `booking_datetime` | datetime | When the appointment was booked |
| `lead_time_hours` | float | Hours between booking and appointment |
| `booking_channel` | str | web / phone / in_person |
| `appointment_type` | str | new / followup |
| `sms_sent` | int | Reminder SMS sent (0/1) |
| `sms_lead_hours` | float | Hours before appointment SMS was sent |
| `distance_km` | float | Patient-to-clinic distance |
| `clinic_load_ratio` | float | clinic_day_appt_count / capacity_daily |
| `label_noshow` | int | **TARGET** — 1=no-show, 0=attended (train only) |

### patients.csv

| Column | Type | Description |
|--------|------|-------------|
| `patient_id` | int | Primary key |
| `age` | int | Patient age |
| `sex` | str | M / F |
| `ses_score` | float | Socioeconomic score (0–1) |
| `chronic_count` | int | Number of chronic conditions |
| `has_phone` | int | Phone on file (0/1) |
| `prior_noshow_rate` | float | Historical no-show rate (pre-2025) |
| `area_id` | int | Synthetic geographic area |

### clinics.csv

| Column | Type | Description |
|--------|------|-------------|
| `clinic_id` | int | Primary key |
| `specialty` | str | Medical specialty |
| `capacity_daily` | int | Daily appointment capacity |
| `sms_policy_prob` | float | Clinic's SMS sending probability |
| `is_cold_start_clinic` | int | 1 = clinic appears only in test set |
