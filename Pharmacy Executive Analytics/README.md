
# Pharmacy Executive Analytics

## Project Overview

An interactive Power BI dashboard developed to monitor pharmacy operations, analyze hourly demand, evaluate delivery performance, and track prescription and vaccination activity.

The project demonstrates how operational data can be transformed into actionable insights for healthcare and pharmacy management.

## Report Pages

### 1. Executive Overview
- Key operational performance indicators
- Month-over-month and year-over-year comparisons
- Peak demand identification
- Pharmacy-level performance analysis

### 2. Hourly Demand and Throughput
- Hourly order and delivery trends
- Prescription activity analysis
- Vaccination activity monitoring
- Historical demand comparisons

### 3. Delivery Performance
- On-time delivery analysis
- Late delivery monitoring
- Service-level threshold tracking
- Exception identification by pharmacy and hour

## Key Insights

| Performance Indicator | November 2026 |
|---|---:|
| Orders Received | 46,779 |
| Deliveries Completed | 40,800 |
| Prescriptions Processed | 63,367 |
| Vaccinations Recorded | 9,295 |
| On-Time Delivery Rate | 95.1% |
| Year-over-Year Order Growth | 28.7% |
| Peak Demand (UTC) | 16:00 |
| Service Exceptions | 47 |

## Tools and Technologies

- Microsoft Power BI Desktop
- DAX
- Power Query
- SQL
- Python
- Dimensional Data Modeling
- Power Automate (proposed alert workflow)

## Data Modeling

The semantic model follows a star schema, connecting hourly pharmacy activity to date, hour, and pharmacy dimensions.

DAX measures support dynamic reporting, performance comparisons, and operational KPI calculations.

## Data Quality and Validation

Eight automated data quality checks were executed using Python and SQL, covering:

- Record uniqueness
- Referential integrity
- Data completeness
- Monthly and hourly reconciliation
- Valid data ranges
- Service exception calculations
- Division-by-zero handling

## Dataset

The project uses 8,736 synthetic aggregate activity records across four simulated pharmacy locations.

No confidential healthcare, patient, or customer data is included.

## Future Enhancements

- Azure SQL integration
- Automated data refresh
- Deployment of Power Automate email alerts
- Expanded operational reporting

## Author

**Cynthia Ocansey**

Data Analyst | Business Intelligence | Power BI


