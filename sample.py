"""Generate an original, nine-page PDF about a fictional community makerspace."""

import argparse
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate


TOPICS = [
    ("Membership", "New members attend a 30-minute orientation before booking equipment.",
     "An orientation host explains shared-storage labels and shows members how to reserve workstations. Visitors can attend a tour without joining."),
    ("Booking", "Members can reserve a workstation up to seven days in advance.",
     "The booking calendar lists each workstation separately. Cancel a reservation you cannot use so another member can take the slot."),
    ("Workshop schedule", "Introductory woodworking sessions run on Tuesdays at 6 p.m.",
     "Each session starts with a demonstration and includes supervised practice. Sign up at the front desk if the online slot is full."),
    ("Equipment checkout", "Portable tools may be checked out for up to 48 hours.",
     "Bring your membership card when picking up a tool. The checkout desk checks returned tools against the inventory sheet."),
    ("Materials", "Members store active projects on the labeled shelves for up to two weeks.",
     "Attach a project name and pickup date. The communal scrap bin is separate from the active project shelves."),
    ("3D printing", "The 3D printing room stocks PLA filament in four colors.",
     "Check the estimated print time before reserving a printer. The front desk keeps a sample of each available color."),
    ("Electronics", "The electronics benches are open on Saturdays from 10 a.m. to 4 p.m.",
     "Each bench has a multimeter and a set of hand tools. Small components are sorted in labeled drawers."),
    ("Volunteer shifts", "Volunteer shifts last two hours.",
     "A shift begins with a handover from the previous volunteer. The incoming volunteer checks the bookings and records any missing supplies."),
    ("Community events", "The monthly open house takes place on the first Sunday.",
     "Members can display finished projects at the open house. The event includes short tours and a tour-specific sign-in sheet."),
]


def make_sample(path: Path) -> None:
    styles = getSampleStyleSheet()
    story = []
    for index, (title, rule, detail) in enumerate(TOPICS):
        if index:
            story.append(PageBreak())
        story.extend([
            Paragraph("Cedar Lane Makerspace Handbook", styles["Title"]),
            Paragraph(title, styles["Heading1"]),
            Paragraph(rule, styles["BodyText"]),
            Paragraph(detail, styles["BodyText"]),
        ])
    document = SimpleDocTemplate(
        str(path), pagesize=letter, title="Cedar Lane Makerspace Handbook",
    )

    def number_page(canvas, doc):
        canvas.drawRightString(letter[0] - 72, 36, f"Page {doc.page}")

    document.build(story, onFirstPage=number_page, onLaterPages=number_page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("sample.pdf"))
    path = parser.parse_args().output
    make_sample(path)
    print(f"Wrote {path}")
