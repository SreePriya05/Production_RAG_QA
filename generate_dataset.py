"""Regenerate the fictional NovaTech corpus. No real employee records."""

import json
from pathlib import Path
from textwrap import wrap

from docx import Document
from reportlab.pdfgen.canvas import Canvas

ROWS = """HR
travel|Travel and Expense Policy|staff|Meals|Employees can claim up to $75 per day for meals when travelling.|Attach itemised receipts within ten days of returning.
leave|Annual Leave Handbook|staff|Vacation|Employees receive 22 paid vacation days per year.|Request consecutive weeks through the people portal before booking flights.
parental|Family Benefits|staff|Parental leave|New parents receive 16 weeks of paid parental leave.|Submit the expected start date to People Operations.
orientation|Intern Handbook|all|Orientation|Intern orientation starts at 9 AM on Monday.|Meet your mentor at reception and bring your badge.
wellness|Wellness Programme|staff|Fitness|The gym reimbursement limit is $40 per month.|Upload proof of membership with the expense claim.
salary|Compensation Review|hr_manager|Salary reviews|Annual salary reviews take place in April.|Managers submit recommendations to the compensation committee.
hiring|Recruitment Guide|hr_manager|Interview panel|Each interview panel requires three reviewers.|Record feedback independently before the panel discussion.
Finance
q3|Q3 Financial Report|finance_manager|Revenue|Q3 revenue was $12.5 million.|The controller reconciled sales against the signed quarterly ledger.
budget|Annual Operating Budget|finance_manager|Marketing|The annual marketing budget is $800,000.|Transfers between cost centres require controller approval.
forecast|Quarterly Outlook|finance_manager|Growth|The projected Q4 growth rate is 8 percent.|The projection assumes stable renewal volumes.
invoices|Supplier Payments|staff|Invoices|Supplier invoices are paid within 30 days.|Payments require a matching purchase order.
audit|Internal Audit Calendar|finance_manager|Audit|The internal audit begins on 15 November.|Department leads must reconcile open items before fieldwork.
reserve|Treasury Reserve Policy|executive|Liquidity|The minimum cash reserve is $4 million.|Only the board can approve a temporary exception.
margin|Profitability Summary|finance_manager|Margin|The operating margin was 18 percent.|The calculation excludes discontinued operations.
Engineering
deploy|Release Guide|engineer|Deployment|Production deployments occur on Tuesdays.|A release owner must confirm the staging smoke tests.
review|Code Review Guidelines|staff|Pull requests|Every pull request needs two approvals.|Authors must resolve blocking comments before merging.
availability|Service Objectives|staff|Uptime|The monthly uptime target is 99.95 percent.|The platform team reviews downtime at the monthly meeting.
sprint|Delivery Handbook|all|Planning|Each development sprint lasts 14 days.|The team reviews unfinished work during planning.
coverage|Testing Standards|engineer|Coverage|Minimum unit test coverage is 85 percent.|Add regression tests for every confirmed defect.
runtime|Application Platform|engineer|Runtime|The supported Python version is 3.12.|Update the environment lock after compatibility testing.
rotation|On Call Handbook|engineer|Rotation|The on call rotation changes every Friday.|Document outstanding alerts in the handover log.
Legal
nda|Confidentiality Agreements|staff|NDA|The standard NDA duration is three years.|Use the approved template before sharing project material.
retention|Records Schedule|staff|Contracts|Signed contracts must be retained for seven years.|Archive original signatures in the records library.
vendor|Vendor Agreement Review|legal_manager|Turnaround|Vendor agreement reviews take five business days.|Provide the draft agreement and the business sponsor.
privacy|Privacy Requests|all|Requests|Privacy requests go to privacy@novatech.example.|Include the request type and preferred contact channel.
brand|Brand Permissions|all|Logo|External logo use requires written permission.|Submit the proposed layout to the brand team.
dispute|Dispute Procedures|legal_manager|Mediation|The mediation window is 45 days.|Counsel records the outcome in the matter register.
acquisition|Acquisition Planning|executive|Project|The acquisition project codename is Cedar.|The board reviews the diligence summary each quarter.
IT
help|Service Desk Guide|all|Support|The IT help desk opens at 8 AM.|Include your asset number when opening a ticket.
laptop|Equipment Lifecycle|staff|Laptops|Company laptops are replaced every four years.|Return the previous device to inventory after migration.
wifi|Visitor Handbook|all|Guest WiFi|Guest WiFi access expires after 12 hours.|Visitors request a guest pass at reception.
storage|Cloud Storage Policy|staff|Quota|The personal cloud storage quota is 50 GB.|Move shared project files to the team workspace.
loan|Device Lending|all|Loan period|Loan devices must be returned within ten days.|Return the charger with the loan device.
backup|Backup Schedule|it_admin|Backups|Daily backups begin at 2 AM.|Record completion in the operations journal.
tickets|Service Desk Escalation|it_admin|Escalation|Urgent tickets are escalated after 20 minutes.|Notify the duty lead of unresolved service interruptions."""
ROLES = [
    "intern",
    "employee",
    "hr_manager",
    "finance_manager",
    "engineer",
    "legal_manager",
    "it_admin",
    "executive",
]


def generate():
    meta = {}
    for row in ROWS.splitlines():
        if "|" not in row:
            dept = row
            continue
        slug, title, group, heading, fact, note = row.split("|")
        ident = dept.lower() + "_" + slug
        ext = ["pdf", "docx", "md", "txt", "pdf", "docx", "md"][len(meta) % 7]
        path = Path("data/documents") / dept / f"{ident}.{ext}"
        path.parent.mkdir(parents=True, exist_ok=True)
        roles = {"all": ROLES, "staff": ROLES[1:]}.get(
            group, sorted({group, "executive"})
        )
        level = {"all": "public", "staff": "internal"}.get(
            group,
            "restricted"
            if dept == "Finance" or group == "executive"
            else "confidential",
        )
        meta[path.name] = dict(
            doc_id=ident,
            title=title,
            department=dept,
            sensitivity=level,
            allowed_roles=roles,
            last_updated="2026-10-15",
        )
        sections = [
            (
                "Scope",
                f"NovaTech Solutions uses this {title.lower()} for its 2026 operations. The {dept} team owns this guidance and reviews exceptions.",
            ),
            (heading, fact),
            ("Procedure", note),
        ]
        table = [["Review owner", "Review cycle"], [dept, "Annual"]]
        if ext == "docx":
            doc = Document()
            doc.add_heading(title, 1)
            for h, p in sections:
                doc.add_heading(h, 2)
                doc.add_paragraph(p)
            t = doc.add_table(rows=2, cols=2, style="Table Grid")
            for i, line in enumerate(table):
                for j, val in enumerate(line):
                    t.cell(i, j).text = val
            doc.save(path)
        elif ext == "pdf":
            c = Canvas(str(path), invariant=1)
            c.setTitle(title)
            c.setFont("Helvetica-Bold", 20)
            c.drawString(48, 785, title)
            y = 730
            for h, p in sections:
                c.setFont("Helvetica-Bold", 15)
                c.drawString(48, y, h)
                c.setFont("Helvetica", 11)
                y -= 23
                for line in wrap(p, 83):
                    c.drawString(48, y, line)
                    y -= 17
                y -= 24
            c.grid([48, 220, 400], [y, y - 24, y - 48])
            for i, line in enumerate(table):
                for j, val in enumerate(line):
                    c.drawString(55 + 172 * j, y - 16 - 24 * i, val)
            c.save()
        else:
            body = (
                "# " + title + "\n\n" + "".join(f"## {h}\n{p}\n\n" for h, p in sections)
            )
            body += (
                "| Review owner | Review cycle |\n|---|---|\n| "
                + dept
                + " | Annual |\n"
            )
            path.write_text(body, encoding="utf8")
    Path("data/metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    generate()
