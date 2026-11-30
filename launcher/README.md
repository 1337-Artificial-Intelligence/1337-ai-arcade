# Arcade Launcher

The central entry point for 1337 AI Arcade, providing participants
with a unified interface to discover and access available games,
experiments, and AI challenges.

## Objectives

- Provide a centralized interface for all arcade projects.
- Display project descriptions, instructions, and availability.
- Simplify access to individual games and challenges.
- Maintain consistent 1337 AI Club branding.
- Provide access to the arcade leaderboard.

## Project Integration

Each project remains independent and may use its own programming
languages, frameworks, dependencies, and execution environment.

The launcher should support multiple integration methods.

### Web Applications

Projects implemented as standalone web applications, such as
Next.js, React, or other web frameworks, can be accessed through
their respective URLs.

The launcher can redirect participants to either a locally hosted
application or an externally deployed website.

### Native Applications

Projects using Python GUI libraries, Pygame, Qt, C++, or other
native technologies may require their own execution process.

Where possible, the launcher should communicate with a local
process manager capable of starting and stopping these applications.

Each project should document its installation requirements and
startup commands.

### Manual Execution

If automatic execution is unavailable or impractical, a club
member can manually launch the project on its designated machine.

The launcher should still display the project, its description,
instructions, and availability.

## Initial Scope

- Centralized arcade homepage.
- Project selection interface.
- Project descriptions and instructions.
- External and local URL redirection.
- Native application launch support where feasible.
- Manual execution fallback.
- Leaderboard access.

## Future Directions

- Automatic project discovery.
- Standardized project configuration.
- Local process management.
- Application health monitoring.
- Project availability indicators.
- Multi-machine support.
- Kiosk mode for public events.
- Centralized session management.
- Integration with the leaderboard.
- Automatic score submission from supported projects.

## Design Principles

The launcher must remain optional infrastructure.

Individual projects should be fully functional without the
launcher and should not be required to adopt a specific framework,
language, or communication protocol.
