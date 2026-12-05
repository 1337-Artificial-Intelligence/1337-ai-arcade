# 1337 AI Arcade — Leaderboard

Responsive arcade layout using the club-inspired dark and magenta palette, shadcn/ui primitives, a top-three podium, competition statistics, relative score bars and individual participant profiles. Protected administration and persistent scoring from the previous milestone remain unchanged.

## Run locally

Requires Node.js 22.13+.

```sh
npm ci
cp .env.example .env.local
node -e "console.log(require('node:crypto').randomBytes(48).toString('hex'))"
```

Set `SESSION_SECRET` to the generated value and configure `ADMIN_ACCOUNTS` with a password of at least 12 characters. Keep `.env.local` private. SQLite creates its database automatically.

```sh
npm run dev
```

Public: http://localhost:3000 · Admin: http://localhost:3000/admin

Optional demo data: `npm run seed` on an empty database. Backend tests: `npm test`.

Click a player to open their individual challenge results. Public leaderboard updates still require a page refresh.
# Arcade Leaderboard

A centralized scoring and ranking platform for 1337 AI Arcade,
designed to track participants and their achievements across
the available games and AI challenges.

## Objectives

- Register participants.
- Track challenge results.
- Award points for completed or won challenges.
- Display participant rankings.
- Encourage friendly competition.
- Simplify score management for club members.

## Technology

- Next.js
- React
- TypeScript

The database, authentication system, and additional technologies
will be determined during implementation.

## Public Interface

The public interface provides participants and spectators with
access to the arcade rankings.

### Features

- Overall leaderboard.
- Participant names or nicknames.
- Total accumulated points.
- Completed and won challenges.
- Individual challenge scores.
- Participant rankings.
- Individual participant profiles.
- Automatic leaderboard refresh.
- Fullscreen display mode for the Club Fair.

## Administration Interface

A protected administration section allows authorized club
members to manage participants and challenge results.

### Participant Management

- Register new participants.
- Edit participant information.
- Search and filter participants.
- View individual participant records.
- Remove invalid or duplicate registrations.

### Challenge Management

- Add and configure challenges.
- Define challenge point values.
- Enable or disable challenges.
- Record completed, won, or lost challenges.

### Score Management

- Award points to participants.
- Deduct or correct incorrectly awarded points.
- Associate points with specific challenges.
- View individual scoring histories.
- Prevent unintended duplicate point awards.
- Record which administrator submitted each result.

## Scoring System

Each challenge may have its own scoring rules and point values.

Club members manually register challenge results through the
administration interface.

Participant rankings are calculated from their accumulated
points across all registered challenges.

Scoring rules should remain configurable to accommodate
different types of games and competitions.

## Example Workflow

1. A club member registers a participant.
2. The participant selects an arcade challenge.
3. The participant completes the challenge.
4. A club member records the challenge result.
5. Points are awarded according to the challenge rules.
6. The public leaderboard reflects the updated ranking.

## Initial Scope

- Public leaderboard.
- Protected administration interface.
- Participant registration and management.
- Challenge configuration.
- Manual score submission and correction.
- Persistent storage.
- Automatic ranking calculation.
- Fullscreen leaderboard display.

## Future Directions

- QR code-based participant identification.
- Participant registration through personal devices.
- Automatic score submission from individual projects.
- Real-time updates.
- Achievement badges.
- Individual challenge leaderboards.
- Multiple competition modes.
- Team-based competitions.
- Event and season management.
- Historical rankings.
- Score audit logs.
- Data export and event statistics.
- Integration with the arcade launcher.

## Design Principles

The leaderboard should operate independently of the individual
arcade projects.

Projects are not required to implement automatic score submission.
Club members must always be able to register and manage results
manually.

The system should remain reusable for future club events,
competitions, and exhibitions.git 