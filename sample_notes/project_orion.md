# Project Orion - Team Notes

## Overview
Project Orion is an internal tool at Zephyr Labs that predicts warehouse restocking needs.
It was started in March 2025 by the logistics team led by Priya Raman.
The first production release, version 1.0, shipped on 14 September 2025.

## Tech Stack
Orion's backend is written in Rust. The dashboard uses Svelte.
Forecasts are produced by a gradient-boosted model called "Falcon", retrained every Sunday at 02:00 UTC.
Data is stored in a PostgreSQL database named `orion_main` hosted in the Frankfurt region.

## Budget
The approved budget for 2025 is 480,000 euros.
Of that, 60 percent goes to cloud costs, 25 percent to salaries of contractors, and 15 percent to licences.
Any spending above 20,000 euros in a single purchase needs approval from the finance director, Tomas Weber.

## Known Issues
1. Forecasts for the Lisbon warehouse are about 12 percent less accurate than other sites because of missing holiday data.
2. The dashboard times out when more than 500 SKUs are selected at once.
3. The Sunday retraining job occasionally fails when the database backup runs late.

## Roadmap
- Q1 2026: add holiday calendars for Portugal and Spain to fix the Lisbon accuracy issue.
- Q2 2026: replace the Svelte dashboard with a mobile-friendly version.
- Q3 2026: open a second region in Singapore.

## On-call
The on-call rotation changes every Monday. Escalations go to Priya Raman first, then to the CTO, Ingrid Solberg.
