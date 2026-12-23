"""Run on your own computer to create the SPLUS_SESSION value."""
import asyncio

from spluslib import SplusClient


async def main():
    client = SplusClient(SplusClient.new_string_session())
    await client.start(input("Phone (+...): "))
    print("\nSPLUS_SESSION (keep it secret):\n")
    print(client.session_string)
    await client.stop()


if __name__ == "__main__":
    asyncio.run(main())
