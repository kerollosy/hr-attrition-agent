// Constraints (idempotent)
CREATE CONSTRAINT department_name_unique IF NOT EXISTS
FOR (d:Department) REQUIRE d.name IS UNIQUE;

CREATE CONSTRAINT job_role_name_unique IF NOT EXISTS
FOR (r:JobRole) REQUIRE r.name IS UNIQUE;

CREATE CONSTRAINT benefit_id_unique IF NOT EXISTS
FOR (b:Benefit) REQUIRE b.id IS UNIQUE;

CREATE CONSTRAINT training_id_unique IF NOT EXISTS
FOR (t:TrainingOpportunity) REQUIRE t.id IS UNIQUE;

CREATE CONSTRAINT hr_policy_id_unique IF NOT EXISTS
FOR (p:HRPolicy) REQUIRE p.policy_id IS UNIQUE;

// Departments (3)
UNWIND [
  {name: "Sales", description: "Revenue generation, account management, and field sales operations."},
  {name: "Research & Development", description: "Scientific research, laboratory operations, manufacturing, and healthcare R&D."},
  {name: "Human Resources", description: "People operations, talent retention, compensation equity, and HR compliance."}
] AS dept
MERGE (d:Department {name: dept.name})
SET d.description = dept.description;

// Job Roles (9)
UNWIND [
  {name: "Sales Executive", work_mode: "Full Hybrid", level_band: "Mid-Senior"},
  {name: "Sales Representative", work_mode: "Partial Hybrid", level_band: "Entry-Mid"},
  {name: "Research Scientist", work_mode: "Partial Hybrid", level_band: "Mid-Senior"},
  {name: "Laboratory Technician", work_mode: "On-Site Flexible Shift", level_band: "Entry-Mid"},
  {name: "Healthcare Representative", work_mode: "Partial Hybrid", level_band: "Mid-Senior"},
  {name: "Manufacturing Director", work_mode: "On-Site Flexible Shift", level_band: "Director"},
  {name: "Research Director", work_mode: "Full Hybrid", level_band: "Director"},
  {name: "Human Resources", work_mode: "Full Hybrid", level_band: "Entry-Senior"},
  {name: "Manager", work_mode: "Full Hybrid", level_band: "Management"}
] AS role
MERGE (r:JobRole {name: role.name})
SET r.work_mode = role.work_mode,
    r.level_band = role.level_band;

// Department -> JobRole relationships (exact IBM HR dataset mappings)
UNWIND [
  {dept: "Sales", role: "Sales Executive"},
  {dept: "Sales", role: "Sales Representative"},
  {dept: "Sales", role: "Manager"},
  {dept: "Research & Development", role: "Research Scientist"},
  {dept: "Research & Development", role: "Laboratory Technician"},
  {dept: "Research & Development", role: "Healthcare Representative"},
  {dept: "Research & Development", role: "Manufacturing Director"},
  {dept: "Research & Development", role: "Research Director"},
  {dept: "Research & Development", role: "Manager"},
  {dept: "Human Resources", role: "Human Resources"},
  {dept: "Human Resources", role: "Manager"}
] AS link
MATCH (d:Department {name: link.dept})
MATCH (r:JobRole {name: link.role})
MERGE (d)-[:CONTAINS_ROLE]->(r);

// HR Policies (6) matching data/hr_docs/
UNWIND [
  {policy_id: "POL-01", title: "Flexible Work & Hybrid Arrangement Policy", category: "HR Policy", source_file: "pol01_flexible_work.md"},
  {policy_id: "POL-02", title: "Overtime Limits & Burnout Prevention Policy", category: "HR Policy", source_file: "pol02_overtime_burnout.md"},
  {policy_id: "POL-03", title: "Compensation Review & Pay Equity Policy", category: "HR Policy", source_file: "pol03_compensation_review.md"},
  {policy_id: "POL-04", title: "Learning, Development & Tuition Support Policy", category: "Employee Development", source_file: "pol04_learning_development.md"},
  {policy_id: "POL-05", title: "Career Progression & Internal Mobility Policy", category: "Employee Development", source_file: "pol05_internal_mobility.md"},
  {policy_id: "POL-06", title: "Manager Retention Check-In & Stay Interview Guide", category: "Retention Guideline", source_file: "pol06_retention_checkin_guide.md"}
] AS pol
MERGE (p:HRPolicy {policy_id: pol.policy_id})
SET p.title = pol.title,
    p.category = pol.category,
    p.source_file = pol.source_file;

// Benefits (8) grounded in POL-01 to POL-04
UNWIND [
  {id: "BEN-01", name: "Full Hybrid Work Arrangement (Up to 3 Remote Days/Wk)", category: "Flexible Work", description: "Up to 3 remote days per week with flexible core hours (10:00 AM - 3:00 PM) and compressed workweek eligibility after 6 months.", policy_id: "POL-01"},
  {id: "BEN-02", name: "Partial Hybrid Work Arrangement (1-2 Remote Days/Wk)", category: "Flexible Work", description: "1 to 2 remote days per week for non-client-facing, documentation, or data-analysis work with flexible core hours.", policy_id: "POL-01"},
  {id: "BEN-03", name: "Flexible Shift & Compressed 4x10 Schedule", category: "Flexible Work", description: "Staggered shift start times (7:00 AM - 10:00 AM) and compressed 4x10 schedule options for on-site primary roles.", policy_id: "POL-01"},
  {id: "BEN-04", name: "Remote Workspace Stipend ($500) & Internet Allowance ($50/mo)", category: "Work-Life Support", description: "One-time $500 ergonomic remote setup stipend plus $50/month home-internet allowance for approved hybrid roles.", policy_id: "POL-01"},
  {id: "BEN-05", name: "Overtime Recovery Leave & Mandatory Cooldown", category: "Burnout Prevention", description: "Mandatory 7-day no-overtime cooldown after 20+ monthly overtime hours or 3 consecutive overtime weeks, plus up to 4 paid Overtime Recovery Days/year.", policy_id: "POL-02"},
  {id: "BEN-06", name: "Wellness & Burnout Prevention Stipend ($600/yr) + EAP", category: "Wellness", description: "Annual $600 wellness stipend for counseling, fitness, or ergonomic recovery plus 8 free confidential EAP sessions per year.", policy_id: "POL-02"},
  {id: "BEN-07", name: "Annual L&D Budget ($2,500) & Tuition Reimbursement ($5,000/yr)", category: "Learning & Development", description: "$2,500 annual L&D budget (after 3 months) and up to $5,000/year tuition reimbursement (after 1 year) with up to 4 paid study hours/week.", policy_id: "POL-04"},
  {id: "BEN-08", name: "Off-Cycle Market Equity & Retention Pay Review", category: "Compensation", description: "Targeted 5% to 15% market equity or retention pay adjustment review when compensation falls below band or progression stalls.", policy_id: "POL-03"}
] AS ben
MERGE (b:Benefit {id: ben.id})
SET b.name = ben.name,
    b.category = ben.category,
    b.description = ben.description
WITH b, ben
MATCH (p:HRPolicy {policy_id: ben.policy_id})
MERGE (b)-[:GOVERNED_BY]->(p);

// Training Opportunities (6) grounded in POL-04 and POL-05
UNWIND [
  {id: "TRN-01", name: "Leadership Track", format: "Cohort & Coaching", duration: "12 weeks", description: "Executive communication, workload design, and people coaching for directors, managers, and senior leads.", policy_id: "POL-04"},
  {id: "TRN-02", name: "Sales Mastery & Account Strategy", format: "Workshop & Mentoring", duration: "8 weeks", description: "Consultative selling, pipeline hygiene, and sustainable territory negotiation for Sales roles.", policy_id: "POL-04"},
  {id: "TRN-03", name: "Applied R&D Certification", format: "Technical Certification", duration: "10 weeks", description: "Experimental design, regulatory standards, and clinical/domain translation for R&D specialists.", policy_id: "POL-04"},
  {id: "TRN-04", name: "Technical Lab Upskilling", format: "Hands-On Lab Program", duration: "8 weeks", description: "Instrument automation, QA/QC analytics, and laboratory safety leadership.", policy_id: "POL-04"},
  {id: "TRN-05", name: "People Analytics & HRBP Program", format: "Certification Track", duration: "8 weeks", description: "Workforce planning, retention diagnostics, and compensation equity modeling for HR professionals.", policy_id: "POL-04"},
  {id: "TRN-06", name: "Cross-Functional Mentorship & Job Shadowing", format: "Mentorship & Rotation", duration: "6 months (16 hrs/qtr shadowing)", description: "Bi-weekly mentorship and 16 hours/quarter structured job shadowing or 60-day stretch projects to support internal mobility.", policy_id: "POL-05"}
] AS trn
MERGE (t:TrainingOpportunity {id: trn.id})
SET t.name = trn.name,
    t.format = trn.format,
    t.duration = trn.duration,
    t.description = trn.description
WITH t, trn
MATCH (p:HRPolicy {policy_id: trn.policy_id})
MERGE (t)-[:GOVERNED_BY]->(p);

// Department -> HRPolicy relationships (all departments governed by POL-01..POL-06)
MATCH (d:Department), (p:HRPolicy)
MERGE (d)-[:GOVERNED_BY]->(p);

// JobRole -> Benefit relationships
UNWIND [
  {role: "Sales Executive", benefits: ["BEN-01", "BEN-04", "BEN-05", "BEN-06", "BEN-07", "BEN-08"]},
  {role: "Manager", benefits: ["BEN-01", "BEN-04", "BEN-05", "BEN-06", "BEN-07", "BEN-08"]},
  {role: "Human Resources", benefits: ["BEN-01", "BEN-04", "BEN-05", "BEN-06", "BEN-07", "BEN-08"]},
  {role: "Research Director", benefits: ["BEN-01", "BEN-04", "BEN-05", "BEN-06", "BEN-07", "BEN-08"]},
  {role: "Sales Representative", benefits: ["BEN-02", "BEN-04", "BEN-05", "BEN-06", "BEN-07", "BEN-08"]},
  {role: "Healthcare Representative", benefits: ["BEN-02", "BEN-04", "BEN-05", "BEN-06", "BEN-07", "BEN-08"]},
  {role: "Research Scientist", benefits: ["BEN-02", "BEN-04", "BEN-05", "BEN-06", "BEN-07", "BEN-08"]},
  {role: "Laboratory Technician", benefits: ["BEN-03", "BEN-05", "BEN-06", "BEN-07", "BEN-08"]},
  {role: "Manufacturing Director", benefits: ["BEN-03", "BEN-05", "BEN-06", "BEN-07", "BEN-08"]}
] AS item
MATCH (r:JobRole {name: item.role})
UNWIND item.benefits AS ben_id
MATCH (b:Benefit {id: ben_id})
MERGE (r)-[:ELIGIBLE_FOR_BENEFIT]->(b);

// JobRole -> TrainingOpportunity relationships
UNWIND [
  {role: "Sales Executive", trainings: ["TRN-01", "TRN-02", "TRN-06"]},
  {role: "Sales Representative", trainings: ["TRN-02", "TRN-06"]},
  {role: "Research Scientist", trainings: ["TRN-01", "TRN-03", "TRN-06"]},
  {role: "Healthcare Representative", trainings: ["TRN-03", "TRN-06"]},
  {role: "Laboratory Technician", trainings: ["TRN-04", "TRN-06"]},
  {role: "Manufacturing Director", trainings: ["TRN-01", "TRN-06"]},
  {role: "Research Director", trainings: ["TRN-01", "TRN-06"]},
  {role: "Human Resources", trainings: ["TRN-05", "TRN-06"]},
  {role: "Manager", trainings: ["TRN-01", "TRN-06"]}
] AS item
MATCH (r:JobRole {name: item.role})
UNWIND item.trainings AS trn_id
MATCH (t:TrainingOpportunity {id: trn_id})
MERGE (r)-[:HAS_TRAINING]->(t);
